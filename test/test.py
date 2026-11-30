"""Numerical identity tests, not regeneration of manuscript results."""
import unittest
import numpy as np
from src.peuler_numerics import (compute_sn,compute_bn,
    peuler_path_sols_generator,aligned_time_horizons,EulerPoly_full_additive,
    EulerPoly_coupling_full_additive,h_sequence,Tl_generator,Nl_generator,
    L_value,h_star,_integer_steps)

def drift(x):
    return 1-np.asarray(x)-.1*np.asarray(x)**3

class CleanupTests(unittest.TestCase):
    def test_cutoff_cubic(self):
        for a in (.125,.25,.5):
            for k in (6,10,14):
                h=2.**-k
                self.assertAlmostEqual(compute_sn(1/h,a,1,1,drift),(10*h**-a)**(1/3),places=10)
    def test_cutoff_asymmetric_scalar(self):
        b=lambda x:-np.asarray(x)-np.where(np.asarray(x)>=0,np.asarray(x),3*np.asarray(x))
        self.assertAlmostEqual(compute_sn(81,.5,1,0,b),3.)
    def test_b0(self):
        self.assertEqual(float(compute_bn(0.,.01,4,.25,1,1,drift)),1)
    def test_piecewise(self):
        h,a=2.**-10,.25
        s=compute_sn(1/h,a,1,1,drift)
        x=np.array([-s,-(s-1),-(s-2),0,s-2,s-1,s,100.])
        t=np.where(abs(x)<=s-1,1,np.where(abs(x)<s,s-abs(x),0))
        r=np.where(abs(x)<=s-2,0,np.where(abs(x)<s-1,abs(x)-s+2,1))
        expected=1-x-t*(1-drift(x)-x)-h**-a*r*x
        np.testing.assert_allclose(compute_bn(x,h,s,a,1,1,drift),expected,rtol=1e-13,atol=1e-13)
    def test_infinite_cutoff(self):
        x=np.array([-5.,0,5])
        np.testing.assert_array_equal(compute_bn(x,.01,np.inf,.25,1,1,drift),drift(x))
    def test_invalid_cutoff(self):
        with self.assertRaises(ValueError): compute_bn(0,.01,2,.25,1,1,drift)
    def test_finite_outer_drift(self):
        self.assertTrue(np.isfinite(compute_bn(np.array([1e110]),.01,4,.25,1,1,drift)).all())
    def test_pathwise_noise_identity(self):
        from unittest.mock import patch
        z=np.random.default_rng(7).normal(size=(20,32))
        W=np.c_[np.zeros(20),np.cumsum(z,axis=1)]
        with patch('src.peuler_numerics.compute_sn',return_value=np.inf):
            values=peuler_path_sols_generator(W,[1/8,1/16,1/32],1/32,.25,1,0,lambda x:np.zeros_like(x),.7,0)
        for value in values:
            np.testing.assert_allclose(value,.7*np.sqrt(1/32)*z.sum(axis=1),atol=2e-15)
    def test_incompatible_path_time(self):
        with self.assertRaises(ValueError):
            peuler_path_sols_generator(np.zeros((2,8)),[.2],.1,.25,1,1,drift,1,0)
    def test_coarse_fine_noise_identity(self):
        np.random.seed(123)
        c,f=EulerPoly_coupling_full_additive(np.zeros(12),0,.125,1.,12,np.inf,np.inf,.25,1,0,lambda x:np.zeros_like(x),.7)
        np.testing.assert_allclose(c,f,atol=1e-15)
    def test_endpoint(self):
        v=EulerPoly_full_additive(0,.125,1.,3,np.inf,.25,1,1,lambda x:np.ones_like(x),0)
        np.testing.assert_array_equal(v,np.ones(3))
        with self.assertRaises(ValueError): _integer_steps(.3,.125)
    def test_alignment(self):
        hs=np.array(h_sequence(.5,.125,5)); ts=-1.1*np.log(hs)/2
        at=aligned_time_horizons(hs,ts)
        self.assertTrue(np.all(at>=ts-1e-13)); self.assertTrue(np.all(at-ts<hs[0]+1e-13))
        for k in range(1,len(hs)):
            _integer_steps(at[k-1],hs[k-1]); _integer_steps(at[k]-at[k-1],hs[k])
            self.assertEqual(_integer_steps(at[k-1],hs[k])%2,0)
    def test_time_uses_h0(self):
        hs=np.array([.5,.25,.125])
        np.testing.assert_array_equal(Tl_generator(hs,1,.25,1.01),aligned_time_horizons(hs,-1.01*np.log(hs)/2))
    def test_allocation(self):
        hs=np.array(h_sequence(.5,.25,9))
        for b in (.2,1,1.01,2):
            ns=np.array(Nl_generator(.03,.7,hs,b))
            self.assertTrue(np.all(ns>=1))
            self.assertLessEqual(np.sum(.7*hs**b/ns),.03**2/2*(1+1e-12))
    def test_finest_level_bias(self):
        for eps in (1.,.1,.01,.001):
            K=L_value(eps,.5,.125,.3,.5); hs=h_sequence(.5,.125,K)
            self.assertEqual(len(hs),K+1)
            self.assertLessEqual(.3*hs[-1]**.5,eps/np.sqrt(2)*(1+1e-12))
    def test_stability_bound(self):
        for L in (.1,1,10):
            for a in (.1,.25,.49):
                h=h_star(L,a)
                self.assertLess(h,min(1,1/L))
                self.assertLessEqual(2*(L+1)**2*h**(1-2*a),L/2*(1+1e-12))

if __name__=='__main__': unittest.main(verbosity=2)
