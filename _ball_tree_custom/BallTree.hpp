#ifndef ROTICP_BALL_TREE_HPP
#define ROTICP_BALL_TREE_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

using std::size_t;
using Point = std::vector<double>;

// The index view is adapted from scikit-learn's Ball Tree (see NOTICE.scikit-learn).
// All nodes share one permutation of the target points.
class VectorView {
    std::vector<size_t>& data;
    size_t start;
    size_t count;

public:
    explicit VectorView(std::vector<size_t>& indices)
        : data(indices), start(0), count(indices.size()) {}

    VectorView(const VectorView& parent, size_t offset, size_t size)
        : data(parent.data), start(parent.start + offset), count(size) {}

    size_t size() const { return count; }
    size_t operator[](size_t i) const { return data[start + i]; }
    auto begin() const { return data.begin() + start; }
    auto end() const { return begin() + count; }
};

inline double euclidean_dist(const Point& p1, const Point& p2) {
    double dist = 0;
    for (size_t i = 0; i < p1.size(); ++i) {
        double delta = p1[i] - p2[i];
        dist += delta * delta;
    }
    return std::sqrt(dist);
}

inline double roticp_dist_lin(const Point& p1, const Point& p2) {
    double norm_u = 0;
    double norm_v = 0;
    double ip = 0;
    for (size_t i = 0; i < p1.size(); ++i) {
        norm_u += p1[i] * p1[i];
        norm_v += p2[i] * p2[i];
        ip += p1[i] * p2[i];
    }
    norm_u = std::sqrt(norm_u);
    norm_v = std::sqrt(norm_v);
    return std::fabs(norm_u - norm_v) + 1.57079632679 * (1 - ip / (norm_u * norm_v));
}

using Distance = double (*)(const Point&, const Point&);

class Node {
    Distance distance;
    const std::vector<Point>& points;
    VectorView indices;
    std::unique_ptr<Node> left, right;
    Point centroid;
    double radius = 0;

    double calculate_lb(const Point& p) const {
        return std::max(distance(p, centroid) - radius, 0.0);
    }

public:
    Node(const std::vector<Point>& points, VectorView indices, size_t leaf_size, Distance distance)
        : distance(distance), points(points), indices(indices) {
        const size_t num = indices.size();
        const size_t dim = points[0].size();
        if (num == 1) {
            centroid = points[indices[0]];
            return;
        }

        centroid = Point(dim, 0);
        for (size_t j = 0; j < dim; ++j) {
            for (size_t i : indices) {
                centroid[j] += points[i][j];
            }
            centroid[j] /= num;
        }
        for (size_t i : indices) {
            radius = std::max(radius, distance(centroid, points[i]));
        }
        if (num <= leaf_size) {
            return;
        }

        // Split at the median along the coordinate with the largest spread.
        double range_max = 0;
        size_t imax = 0;
        for (size_t i = 0; i < dim; ++i) {
            double rmin = points[indices[0]][i];
            double rmax = rmin;
            for (size_t j = 1; j < num; ++j) {
                double value = points[indices[j]][i];
                rmin = std::min(rmin, value);
                rmax = std::max(rmax, value);
            }
            if (rmax - rmin >= range_max) {
                range_max = rmax - rmin;
                imax = i;
            }
        }
        std::sort(indices.begin(), indices.end(), [&](size_t i, size_t j) {
            return points[i][imax] < points[j][imax];
        });

        VectorView left_indices(indices, 0, num / 2);
        VectorView right_indices(indices, num / 2, num - num / 2);
        left = std::make_unique<Node>(points, left_indices, leaf_size, distance);
        right = std::make_unique<Node>(points, right_indices, leaf_size, distance);
    }

    void query_knn(const Point& q, const std::vector<double>& norms,
                   size_t k, std::vector<size_t>& nn_ind,
                   std::vector<double>& nn_dist, double dist_lb = -1) const {
        if (dist_lb < 0) {
            dist_lb = calculate_lb(q);
        }
        // Retain the original RotICP pruning rule and traversal order.
        if (dist_lb >= nn_dist[k - 1]) {
            return;
        }
        if (!left) {
            for (size_t ind : indices) {
                double dist;
                if (indices.size() == 1) {
                    dist = dist_lb;
                } else if (norms.empty()) {
                    dist = distance(q, points[ind]);
                } else {
                    double norm_u = 0;
                    double ip = 0;
                    for (size_t i = 0; i < q.size(); ++i) {
                        norm_u += q[i] * q[i];
                        ip += q[i] * points[ind][i];
                    }
                    norm_u = std::sqrt(norm_u);
                    dist = std::fabs(norm_u - norms[ind])
                         + 1.57079632679 * (1 - ip / (norm_u * norms[ind]));
                }
                if (dist >= nn_dist[k - 1]) {
                    continue;
                }

                auto pos = std::lower_bound(nn_dist.begin(), nn_dist.end(), dist);
                auto offset = pos - nn_dist.begin();
                nn_dist.insert(pos, dist);
                nn_ind.insert(nn_ind.begin() + offset, ind);
                nn_dist.pop_back();
                nn_ind.pop_back();
            }
        } else {
            double left_lb = left->calculate_lb(q);
            double right_lb = right->calculate_lb(q);
            if (left_lb <= right_lb) {
                left->query_knn(q, norms, k, nn_ind, nn_dist, left_lb);
                right->query_knn(q, norms, k, nn_ind, nn_dist, right_lb);
            } else {
                right->query_knn(q, norms, k, nn_ind, nn_dist, right_lb);
                left->query_knn(q, norms, k, nn_ind, nn_dist, left_lb);
            }
        }
    }
};

class BT {
    std::vector<size_t> indices;
    std::vector<double> norms;
    std::unique_ptr<Node> head_node;

public:
    BT(const std::vector<Point>& points, bool spherical) : indices(points.size()) {
        std::iota(indices.begin(), indices.end(), 0);
        Distance distance = spherical ? roticp_dist_lin : euclidean_dist;
        head_node = std::make_unique<Node>(points, VectorView(indices), 10, distance);
        if (!spherical) {
            return;
        }

        // Only RotICP needs the target point norms.
        for (const Point& point : points) {
            double norm = 0;
            for (double value : point) {
                norm += value * value;
            }
            norms.push_back(std::sqrt(norm));
        }
    }

    void query(const Point& q, std::vector<size_t>& ind_result,
               std::vector<double>& dist_result) const {
        std::vector<double> dists(1, std::numeric_limits<double>::max());
        std::vector<size_t> inds(1, 0);
        head_node->query_knn(q, norms, 1, inds, dists);
        ind_result = inds;
        dist_result = dists;
    }
};

#endif
