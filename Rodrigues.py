#! /usr/bin/python3
#encoding: utf-8

import numpy as np

def skew(v):
    skv = np.roll(np.roll(np.diag(v.flatten()),1,1),-1,0)
    return skv -skv.T

def RodriguesRot(v):
    theta = np.linalg.norm(v)
    v = v / theta
    omega = skew(v)
    return np.eye(3) + np.sin(theta) * omega + (1.-np.cos(theta)) * np.dot(omega,omega)

