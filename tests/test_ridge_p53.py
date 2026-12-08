"""Regressioni P.5.3, solo dati sintetici e NumPy."""
import json
import unittest
import numpy as np
from src.evaluation.ridge import (H, W, Q, ALPHA, window_features, fit_ridge, predict_point,
                            fit_oof, predict_quantiles, spatial_folds, hash_ids)


def fixture():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(90, 3, len(H)))
    last = rng.uniform(.1,.8, size=(90,3))
    y = last[:,None,:]+x[...,:3]*.05+rng.normal(0,.01,size=(90,3,3))
    valid = np.ones_like(y, bool)
    areas = np.repeat(['A','B','C','D','E','F'],15)
    ids = np.asarray([f'id/{i}' for i in range(len(x))])
    return x,last,y,valid,areas,ids


def window():
    h, f = np.ones((11,21),np.float32), np.ones((15,21),np.float32)
    h[:,18:] = np.nan
    h[[0,5,10],18:] = np.arange(9).reshape(3,3)/10
    f[:,18:] = np.nan
    return h,f,~np.isfinite(h),~np.isfinite(f),np.array([4,9,14])


class TestRidgeP53(unittest.TestCase):
    def test_feature_contract(self):
        x,last=window_features(*window())
        self.assertEqual(x.shape,(3,60))
        self.assertEqual(len(H),12)
        self.assertEqual(len(W),60)
        np.testing.assert_array_equal(x[:,9:11], np.full((3,2),5))
        np.testing.assert_array_equal(x[:,11], [5,10,15])
        np.testing.assert_allclose(last,[.6,.7,.8])

    def test_future_prefix_and_vi_independence(self):
        h,f,hm,fm,p=window()
        x,last=window_features(h,f,hm,fm,p)
        f[5:,:8]=2000
        f[:,18:]=12345
        fm[:,18:]=False
        xx,ll=window_features(h,f,hm,fm,p)
        np.testing.assert_array_equal(x[0],xx[0])
        np.testing.assert_array_equal(last,ll)
        self.assertFalse(np.array_equal(x[1],xx[1]))
        f[5:,:8]=1
        xx,_=window_features(h,f,hm,fm,p)
        np.testing.assert_array_equal(x,xx)

    def test_weather_mask_not_value(self):
        h,f,hm,fm,p=window()
        fm[:5,0]=True
        x,_=window_features(h,f,hm,fm,p)
        f[:5,0]=9999
        xx,_=window_features(h,f,hm,fm,p)
        np.testing.assert_array_equal(x,xx)
        self.assertEqual(x[0,12+16],1)
        self.assertTrue(np.isnan(x[0,44]))

    def test_closed_form_eda_equivalent(self):
        x,last,y,valid,*_=fixture()
        x[::5,:,1]=np.nan
        m=fit_ridge(x,last,y,valid)
        got=predict_point(m,x,last)
        for s in range(3):
            v=x[:,s]; mu=np.nanmean(v,axis=0)
            z=np.where(np.isfinite(v),v-mu,0)
            z/=np.sqrt((z*z).mean(axis=0))
            r=y[:,s]-last; mean=r.mean(axis=0)
            beta=np.linalg.solve(z.T@z+len(x)*ALPHA*np.eye(len(H)),z.T@(r-mean))
            np.testing.assert_allclose(got[:,s],last+z@beta+mean,atol=1e-12,rtol=1e-12)

    def test_missing_and_fallback(self):
        x,last,y,valid,*_=fixture()
        m=fit_ridge(x,last,y,valid)
        x[0]=np.nan; last[0,1]=np.nan
        bank={'quantiles':list(Q),'offsets':np.broadcast_to([-.1,0,.1],(3,3,3)).tolist()}
        p=predict_quantiles(m,x,last,bank)
        np.testing.assert_array_equal(p[0,:,1,:],np.full((3,3),m['fallback'][1]))
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue((np.diff(p,axis=-1)>=0).all())

    def test_masked_labels_do_not_change_fit(self):
        x,last,y,valid,*_=fixture()
        valid[0]=False
        m=fit_ridge(x,last,y,valid)
        y[0]=99999
        self.assertEqual(m,fit_ridge(x,last,y,valid))

    def test_oof_area_partition_and_exact_bank(self):
        x,last,y,valid,areas,ids=fixture()
        bank=fit_oof(x,last,y,valid,areas,ids)
        masks=spatial_folds(areas)
        np.testing.assert_array_equal(np.sum(masks,axis=0),np.ones(len(x)))
        oof=np.empty_like(y)
        for te,fold in zip(masks,bank['folds']):
            tr=~te
            self.assertFalse(set(areas[tr])&set(areas[te]))
            self.assertEqual(fold['test_ids_sha256'],hash_ids(ids[te]))
            oof[te]=predict_point(fit_ridge(x[tr],last[tr],y[tr],valid[tr]),x[te],last[te])
        np.testing.assert_allclose(bank['offsets'],np.quantile(y-oof,Q,axis=0).transpose(1,2,0),atol=1e-14)
        np.testing.assert_array_equal(bank['counts'],np.full((3,3),len(x)))

    def test_reload_and_point_only(self):
        x,last,y,valid,areas,ids=fixture()
        m=fit_ridge(x,last,y,valid)
        b=fit_oof(x,last,y,valid,areas,ids)
        p=predict_quantiles(m,x,last,b)
        q=predict_quantiles(json.loads(json.dumps(m)),x,last,json.loads(json.dumps(b)))
        np.testing.assert_array_equal(p,q)
        point=predict_quantiles(m,x,last)
        np.testing.assert_array_equal(point[...,0],point[...,2])
        b['offsets'][0][0]=[1,0,-1]
        with self.assertRaises(ValueError):
            predict_quantiles(m,x,last,b)

    def test_bad_folds_or_masks_rejected(self):
        x,last,y,valid,areas,ids=fixture()
        with self.assertRaises(ValueError):
            fit_oof(x,last,y,valid,np.repeat('A',len(x)),ids)
        with self.assertRaises(ValueError):
            fit_oof(x,last,y,valid,areas,np.repeat('duplicate',len(x)))
        valid=valid.astype(int);valid[0]=2
        with self.assertRaises(ValueError):
            fit_ridge(x,last,y,valid)


if __name__=='__main__':
    unittest.main()
