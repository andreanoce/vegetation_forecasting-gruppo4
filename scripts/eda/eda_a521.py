"""A.5.2.1: audit raw del train ufficiale. Verifica in sola lettura integrità strutturale,
distribuzioni, maschere e sovrapposizioni temporali/spaziali del training set ufficiale
(`train_multi_output_clear_sky`). Nessuna lettura degli split ID/OOD o di `future_noise`.
Non modifica dati o pipeline."""

import argparse
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# Costanti della policy EDA.
FOLDER = "train_multi_output_clear_sky"
PARTS = ("fit", "val_s", "val_t", "excluded")

# Aree tenute fuori per la validazione spaziale storica (val_s).
HOLD = {"29TPH", "30TYR", "31TDH", "32TNR", "32VMM", "32VPP", "34TDQ", "34TEL"}

# Soglie temporali tra fit (< 2019-07-01), buffer escluso e val_t (>= 2019-07-08).
CUTOFF = np.datetime64("2019-07-01")
VAL_START = np.datetime64("2019-07-08")

# Conteggi e impronte SHA-256 attesi sul dataset train ufficiale completo.
EXPECTED_COUNTS = {"fit": 81476, "val_s": 4209, "val_t": 12504, "excluded": 6510}
EXPECTED_HASH = "19a4e374a7e433666b29fa06ef5647e3cf6fb94e63d06588c26bf9f157ecfd2d"
EXPECTED_FIT_HASH = "a42b45ceea9f9b8f584f59926e42d0cdd6e50f8c3eb67b2d22d99c99b636c320"

# Schema atteso delle 21 feature (indici 0..17 meteo+calendario, 18..20 VI storici)
FEATURES = (
    [
        "wind",
        "humidity",
        "solar_irradiance",
        "rainfall",
        "pressure",
        "avg_temperature",
        "min_temperature",
        "max_temperature",
        "thick_clouds",
        "thin_clouds",
        "clouds_shadows",
        "day_of_year",
    ]
    + [
        f"day_of_year_fourier_{trig}_{k}"
        for k in (1, 2, 3)
        for trig in ("sin", "cos")
    ]
    + [f"target_history_avg_{j}_clear_sky" for j in ("NDVI", "GNDVI", "EVI")]
)
TARGETS = [f"avg_{j}_clear_sky" for j in ("NDVI", "GNDVI", "EVI")]


def iter_areas(src: Path):
    """Itera sulle coppie (.npz, .json) di ogni area del train, ordinate per nome.
    Supporta sia un archivio .zip (con prefisso fisso PROJECT/DATA/<FOLDER>/)
    sia una cartella locale."""
    if src.is_file():
        with zipfile.ZipFile(src) as z:
            prefix = f"PROJECT/DATA/{FOLDER}/"
            npz_names = sorted(
                name
                for name in z.namelist()
                if name.startswith(prefix) and name.endswith(".npz")
            )
            for name in npz_names:
                area_name = Path(name).stem
                npz_bytes = io.BytesIO(z.read(name))
                meta = json.loads(z.read(name[:-4] + ".json"))
                yield area_name, npz_bytes, meta
    else:
        folder = src if src.name == FOLDER else src / FOLDER
        for path in sorted(folder.glob("*.npz")):
            meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            yield path.stem, path, meta


def stats(x) -> dict:
    """Calcola statistiche descrittive e percentuali di dominio su un vettore 1D."""
    x = np.asarray(x)
    valid = x[np.isfinite(x)].astype(np.float64)
    result = {
        "n": len(x),
        "valid": len(valid),
        "missing_pct": 100 * (1 - len(valid) / len(x)) if len(x) else None,
    }
    if len(valid):
        quantiles = np.quantile(valid, [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1])
        q_names = ("min", "p01", "p05", "p25", "median", "p75", "p95", "p99", "max")
        result.update(zip(q_names, map(float, quantiles)))
        result.update(
            mean=float(valid.mean()),
            std=float(valid.std()),
            zero_pct=float(100 * np.mean(valid == 0)),
            negative_pct=float(100 * np.mean(valid < 0)),
            above_one_pct=float(100 * np.mean(valid > 1)),
            above_100_pct=float(100 * np.mean(valid > 100)),
            below_minus_one_pct=float(100 * np.mean(valid < -1)),
        )
    return result


def profile(src: Path, out: Path) -> None:
    """Esegue l'audit completo sul train e salva tabelle CSV e JSON in `out`."""
    rows = []
    chunks = defaultdict(list)          # Accumula dati validi per (part, side)
    raw_checks = Counter()              # Contatori di coerenza maschere/dominio
    source_groups = defaultdict(list)   # Finestre raggruppate per (area, source_csv)
    target_days = defaultdict(list)     # Valori target per (part, area, csv, giorno)
    history_obs_days = defaultdict(set) # Giorni con almeno una VI osservata in history

    fp = hashlib.sha256()               # Impronta di tutte le finestre e partizioni
    fit_hash = hashlib.sha256()         # Impronta delle sole finestre di fit
    names = set()                       # Aree già lette (controllo univocità)
    semantic = set()                    # Chiavi semantiche univoche delle finestre
    count = Counter()                   # Conteggio finestre per partizione

    # 1. Lettura area per area, validazione schema/metadati e raccolta campioni
    for area, npz, meta in iter_areas(src):
        assert area not in names
        names.add(area)
        assert (
            meta["area"] == area
            and meta["feature_names"] == FEATURES
            and meta["target_names"] == TARGETS
        )

        with np.load(npz, allow_pickle=True) as z:
            h, f, hm, fm, hd, fd, td, t, tm, cl, po = (
                z[k]
                for k in (
                    "history",
                    "future",
                    "history_mask",
                    "future_mask",
                    "history_timestamps",
                    "future_timestamps",
                    "target_timestamps",
                    "target",
                    "target_mask",
                    "climate",
                    "future_target_positions",
                )
            )

        assert len(h) == len(meta["metadata_records"])
        area_chunks = defaultdict(list)

        for i, r in enumerate(meta["metadata_records"]):
            # Conversione timestamp a granularità giornaliera.
            hs = np.asarray(hd[i], dtype="datetime64[D]")
            fs = np.asarray(fd[i], dtype="datetime64[D]")
            ts = np.asarray(td[i], dtype="datetime64[D]")

            # Assegnazione alla partizione secondo la policy storica Foundation.
            part = (
                "val_s"
                if area in HOLD
                else "fit"
                if max(ts[-1], fs[-1]) < CUTOFF
                else "val_t"
                if hs[0] >= VAL_START
                else "excluded"
            )
            count[part] += 1
            fp.update(f"{area}.npz:{i}:{part}\n".encode())

            # Controllo unicità semantica della finestra e coerenza dei metadati.
            csv = r["csv"]
            key = (area, csv, str(hs[0]), str(hs[-1]), tuple(map(str, ts)))
            assert key not in semantic
            semantic.add(key)
            assert r["area"] == area and r["climate"] == str(cl[i])
            assert fs[-1] == ts[-1] and np.array_equal(fs[po[i]], ts)
            for k, v in (
                ("history_start", hs[0]),
                ("history_end", hs[-1]),
                ("future_start", ts[0]),
                ("future_end", ts[-1]),
            ):
                assert str(r[k])[:10] == str(v)

            if part == "fit":
                fit_hash.update(f"{area}.npz:{i}:fit\n".encode())

            # Giorni come interi dall'epoca Unix (1970-01-01) per il calcolo overlap.
            source_groups[(area, csv)].append(
                (part, int(hs[0].astype(int)), int(fs[-1].astype(int)))
            )

            # Registro descrittivo della finestra (per windows.csv.gz).
            rows.append(
                {
                    "part": part,
                    "area": area,
                    "source_csv": csv,
                    "climate": str(cl[i]),
                    "start": str(hs[0]),
                    "origin": str(hs[-1]),
                    "end": str(fs[-1]),
                    "history_days": len(hs),
                    "future_days": len(fs),
                    "h1_days": int((ts[0] - hs[-1]) / np.timedelta64(1, "D")),
                    "h2_days": int((ts[1] - hs[-1]) / np.timedelta64(1, "D")),
                    "h3_days": int((ts[2] - hs[-1]) / np.timedelta64(1, "D")),
                }
            )

            # Le finestre nel buffer temporale escluso non entrano nelle distribuzioni.
            if part == "excluded":
                continue

            # Controllo maschere, assenza di leakage futuro e raccolta valori validi.
            for side, data, mask in (
                ("history", h[i], hm[i]),
                ("future", f[i], fm[i]),
                ("target", t[i], tm[i]),
            ):
                x = np.asarray(data, dtype=np.float32)
                m = np.asarray(mask, dtype=bool)
                assert x.shape == m.shape

                # Verifica discrepanze tra maschera booleana (True = mancante) e valori finiti.
                raw_checks[(part, side, "mask_true_finite")] += int(
                    np.sum(m & np.isfinite(x))
                )
                raw_checks[(part, side, "mask_false_nonfinite")] += int(
                    np.sum(~m & ~np.isfinite(x))
                )

                # Anti-leakage: nel futuro le colonne VI (18:21) non devono essere mai osservate.
                if side == "future":
                    raw_checks[(part, side, "future_vi_observed")] += int(
                        np.sum(~m[:, 18:] & np.isfinite(x[:, 18:]))
                    )

                # Maschera i valori mancanti o non finiti con NaN.
                x = np.where(~m & np.isfinite(x), x, np.nan)

                if side == "history":
                    # Giorni in cui almeno uno dei 3 VI storici è osservato.
                    for d in hs[np.isfinite(x[:, 18:]).any(axis=1)]:
                        history_obs_days[(part, area, csv)].add(int(d.astype(int)))
                if side == "target":
                    # Salva i vettori target per verificare ripetizioni/conflitti sullo stesso giorno.
                    for j, d in enumerate(ts):
                        target_days[(part, area, csv, int(d.astype(int)))].append(
                            x[j].copy()
                        )
                if side == "future":
                    # Nel futuro conserva solo le 18 feature meteo+calendario (esclude le 3 VI).
                    x = x[:, :18]

                area_chunks[(part, side)].append(x)

        for k, arrays in area_chunks.items():
            chunks[k].append(np.concatenate(arrays, axis=0))

        if len(names) % 20 == 0:
            print("Aree lette:", len(names), flush=True)

    # Verifica finale su conteggi e impronte SHA-256 rispetto alla policy attesa.
    assert dict(count) == EXPECTED_COUNTS, count
    assert fp.hexdigest() == EXPECTED_HASH, fp.hexdigest()
    assert fit_hash.hexdigest() == EXPECTED_FIT_HASH, fit_hash.hexdigest()

    # Salva la tabella completa di tutte le finestre.
    df = pd.DataFrame(rows)
    df.to_csv(out / "windows.csv.gz", index=False, compression="gzip")

    # 2. Statistiche di distribuzione e controllo coerenza temperature.
    profiles = []
    for (part, side), arrays in sorted(chunks.items()):
        a = np.concatenate(arrays, axis=0)
        cols = TARGETS if side == "target" else FEATURES[: a.shape[1]]
        for j, name in enumerate(cols):
            profiles.append({"part": part, "side": side, "variable": name, **stats(a[:, j])})

        # Controlla inversioni fisiche tra min_temperature, avg e max.
        if side in ("history", "future"):
            valid = np.isfinite(a[:, 5:8]).all(axis=1)
            raw_checks[(part, side, "temp_valid_rows")] = int(valid.sum())
            raw_checks[(part, side, "temp_inverted_rows")] = int(
                (valid & ((a[:, 6] > a[:, 5]) | (a[:, 5] > a[:, 7]))).sum()
            )
        del a

    pd.DataFrame(profiles).to_csv(out / "distribution.csv", index=False)
    pd.DataFrame(
        [
            {"part": p, "side": s, "check": k, "count": int(v)}
            for (p, s, k), v in raw_checks.items()
        ]
    ).to_csv(out / "mask_and_domain_checks.csv", index=False)

    # Tabelle incrociate per clima, area, anno e mese di origine.
    pd.crosstab(df.climate, df.part).reindex(columns=PARTS, fill_value=0).to_csv(
        out / "climate_counts.csv"
    )
    pd.crosstab(df.area, df.part).reindex(columns=PARTS, fill_value=0).to_csv(
        out / "area_counts.csv"
    )
    df["year"] = df.origin.str[:4]
    df["month"] = df.origin.str[5:7]
    pd.crosstab(df.year, df.part).to_csv(out / "year_counts.csv")
    pd.crosstab(df.month, df.part).to_csv(out / "month_counts.csv")

    # 3. Analisi dipendenze e sovrapposizioni temporali per (area, source_csv).
    dep = {}
    cross = Counter()
    group_sizes = defaultdict(list)
    cross_overlap = Counter()

    for key, group in source_groups.items():
        parts = set(v[0] for v in group)
        # Conta quanti CSV sorgente compaiono in più partizioni.
        for p in parts:
            for q in parts:
                if p < q:
                    cross[(p, q)] += 1

        # Sovrapposizioni interne tra finestre dello stesso CSV nella stessa partizione.
        for p in parts:
            g = sorted((s, e) for part, s, e in group if part == p)
            group_sizes[p].append(len(g))
            d = dep.setdefault(p, Counter())
            d["groups"] += 1
            d["groups_multi"] += len(g) > 1
            d["windows_in_multi_groups"] += len(g) if len(g) > 1 else 0

            overlaps = 0
            shared_days = 0
            has_overlap = np.zeros(len(g), dtype=bool)
            for j, (s, e) in enumerate(g):
                for k in range(j + 1, len(g)):
                    s2, e2 = g[k]
                    if s2 > e:  # Lista ordinata per inizio: nessun altro overlap possibile
                        break
                    overlaps += 1
                    shared_days += min(e, e2) - s2 + 1
                    has_overlap[j] = has_overlap[k] = True

            d["overlapping_pairs"] += overlaps
            d["pair_shared_days"] += shared_days
            d["windows_with_overlap"] += int(has_overlap.sum())
            d["possible_within_csv_pairs"] += len(g) * (len(g) - 1) // 2

        # Sovrapposizioni temporali dirette tra fit e val_t sullo stesso CSV.
        fits = [(s, e) for p, s, e in group if p == "fit"]
        vals = [(s, e) for p, s, e in group if p == "val_t"]
        if fits and vals:
            cross_overlap["fit_val_t_shared_csv"] += 1
            cross_overlap["fit_val_t_overlapping_pairs"] += sum(
                max(s, u) <= min(e, v) for s, e in fits for u, v in vals
            )

    # Analisi dei giorni target ripetuti e coerenza dei loro valori.
    for p in ("fit", "val_s", "val_t"):
        for k in (
            "target_day_rows",
            "unique_csv_target_days",
            "repeated_target_day_rows",
            "target_days_in_history_same_csv",
            "conflicting_repeated_target_days",
            "target_day_keys_repeated",
            "max_target_day_multiplicity",
        ):
            dep[p][k] = 0

    for (p, a, c, day), values in target_days.items():
        d = dep[p]
        n = len(values)
        d["target_day_rows"] += n
        d["unique_csv_target_days"] += 1
        d["repeated_target_day_rows"] += n - 1
        d["target_day_keys_repeated"] += n > 1
        d["max_target_day_multiplicity"] = max(d["max_target_day_multiplicity"], n)
        d["target_days_in_history_same_csv"] += int(day in history_obs_days[(p, a, c)])
        if n > 1:
            v = np.stack(values)
            d["conflicting_repeated_target_days"] += int(
                not np.allclose(v, v[:1], rtol=0, atol=1e-6, equal_nan=True)
            )

    # Riepilogo per partizione (dimensioni, intervalli temporali e lunghezze finestre).
    for p in PARTS:
        sub = df[df.part == p]
        d = dep[p]
        d["windows"] = len(sub)
        d["areas"] = sub.area.nunique()
        d["min_start"] = sub.start.min()
        d["max_end"] = sub.end.max()
        d["largest_area_windows"] = int(sub.area.value_counts().max())
        d["top5_area_windows"] = int(sub.area.value_counts().head(5).sum())
        d["largest_csv_windows"] = int(max(group_sizes[p]))
        d["median_csv_windows"] = float(np.median(group_sizes[p]))
        d["p95_csv_windows"] = float(np.quantile(group_sizes[p], 0.95))
        d["time_stats"] = {
            c: stats(sub[c])
            for c in ("history_days", "future_days", "h1_days", "h2_days", "h3_days")
        }

    # 4. Analisi proxy spaziale dal suffisso dei nomi CSV
    # Proxy spaziale: stessa area e stesso suffisso di otto interi nei nomi CSV.
    # Il significato georeferenziato dei campi non e' documentato: non sono ID fisici verificati.

    fields = df.source_csv.str.extract(
        r"^([^_]+)_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})_((?:-?\d+_){7}-?\d+)\.csv$"
    )
    assert fields.notna().all().all() and (fields[0] == df.area).all()
    df["block_proxy"] = df.area + "|" + fields[3]

    block = {}
    parts_blocks = {}
    for p in PARTS:
        sub = df[df.part == p].copy()
        parts_blocks[p] = set(sub.block_proxy)
        n_csv = sub.groupby("block_proxy").source_csv.nunique()
        sizes = sub.groupby("block_proxy").size()
        origin = pd.to_datetime(sub.origin)

        target_dates = pd.concat(
            [
                pd.DataFrame(
                    {
                        "block_proxy": sub.block_proxy,
                        "source_csv": sub.source_csv,
                        "date": origin + pd.to_timedelta(sub[f"h{i}_days"], unit="D"),
                    }
                )
                for i in (1, 2, 3)
            ],
            ignore_index=True,
        )
        mult = target_dates.groupby(["block_proxy", "date"]).size()
        repeated = mult[mult > 1]
        block[p] = {
            "n_proxy_blocks": len(sizes),
            "n_proxy_blocks_multi_csv": int((n_csv > 1).sum()),
            "windows_in_proxy_blocks_multi_csv": int(sizes[n_csv > 1].sum()),
            "max_windows_per_proxy_block": int(sizes.max()),
            "target_day_rows": len(target_dates),
            "unique_proxy_target_day_keys": len(mult),
            "repeated_proxy_target_day_rows": int((repeated - 1).sum()),
            "repeated_proxy_target_day_keys": len(repeated),
            "max_target_day_multiplicity": int(mult.max()),
        }

    block["fit_val_t_shared_proxy_blocks"] = len(
        parts_blocks["fit"] & parts_blocks["val_t"]
    )
    block["fit_val_s_shared_proxy_blocks"] = len(
        parts_blocks["fit"] & parts_blocks["val_s"]
    )
    (out / "block_proxy.json").write_text(json.dumps(block, indent=2), encoding="utf-8")

    # 5. Scrittura del manifest riassuntivo finale.
    manifest = {
        "source": str(src),
        "train_only": True,
        "feature_weight": "one observed value per window-day-feature (not unique physical day)",
        "target_weight": "one observed value per window-step-index",
        "target_day_key": "area,source_csv,target_date (not physical pixel ID)",
        "partitions": {p: dict(dep[p]) for p in PARTS},
        "cross_partition_csv_groups": {"|".join(k): int(v) for k, v in cross.items()},
        "cross_partition_overlap": dict(cross_overlap),
        "split_sha256": fp.hexdigest(),
        "fit_ids_sha256": fit_hash.hexdigest(),
        "semantic_keys": len(semantic),
    }
    (out / "summary.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
    )

    print(
        json.dumps(
            {p: {k: v for k, v in d.items() if k != "time_stats"} for p, d in dep.items()},
            indent=2,
        ),
        flush=True,
    )
    print("Cross:", dict(cross), "overlap", dict(cross_overlap), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--data", required=True, type=Path, help="Cartella o file .zip del train.")
    ap.add_argument("--out", required=True, type=Path, help="Cartella di output (non deve esistere).")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    profile(a.data, a.out)