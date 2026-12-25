# cython: language_level=3
from libcpp.vector cimport vector
import numpy as np


cdef extern from "BallTree.hpp":
    ctypedef vector[double] Point

    cdef cppclass BT:
        BT(const vector[Point]&, bint) except +
        void query(const Point&, vector[size_t]&, vector[double]&) except +


cdef class BallTree:
    # Each node references points owned by this wrapper.
    cdef vector[Point] points
    cdef BT* tree

    def __cinit__(self, target, *, spherical=True):
        if target.ndim != 2 or target.shape[1] != 3 or not len(target):
            raise ValueError("Expected a nonempty N x 3 target array")
        self.points = target
        self.tree = new BT(self.points, spherical)

    def __dealloc__(self):
        del self.tree

    def query(self, source):
        if source.ndim != 2 or source.shape[1] != 3:
            raise ValueError("Expected an N x 3 source array")
        cdef vector[size_t] ind
        cdef vector[double] dist
        distances = np.empty(len(source), dtype=np.float64)
        indices = np.empty(len(source), dtype=np.int64)
        for i, point in enumerate(source):
            self.tree.query(point, ind, dist)
            distances[i] = dist[0]
            indices[i] = ind[0]
        return distances, indices
