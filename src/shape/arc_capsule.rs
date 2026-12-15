//! A capsule bent along a circular arc: a round rod with a constant bend, as a first-class shape.

use alloc::boxed::Box;

use crate::bounding_volume::{Aabb, BoundingSphere, BoundingVolume};
use crate::mass_properties::MassProperties;
use crate::math::{Matrix, Pose, Real, Vector};
use crate::query::{PointProjection, PointQuery, Ray, RayCast, RayIntersection};
use crate::shape::{FeatureId, PackedFeatureId, Shape, ShapeType, TypedShape};

/// **A capsule whose spine is a circular arc**: every point within `radius` of the arc of radius
/// `bend` about the origin in the XY plane, from angle `-half_angle` to `half_angle` (measured from
/// `+X` toward `+Y`). A rod bent at a constant radius in one plane — a ring, a hook, one turn of a
/// flat coil — is exactly a chain of these.
///
/// **Why this exists rather than a chain of capsules.** A chain of straight capsules round a bend
/// is a faceted bend: its surface steps at every joint, and each capsule is its own sub-shape with
/// its own contact manifold, so a coil resting on a bar touched it through a dozen of them. This
/// shape is the bend itself: its distance field is exact (the distance to the arc, less the
/// radius), so its contacts, ray casts and point projections are exact, and a quarter turn is one
/// piece.
///
/// **It is not convex** (the inside of the bend is concave), so it has no support map, and the
/// dispatcher sends any pair with one in it to [`crate::query::details::contact_manifold_arc_capsule_shape`]:
/// the closest point between the spine and the other shape, found along the arc. That is exact for
/// any shape that can project a point onto itself, convex or not — another arc capsule included —
/// as long as the other shape meets the arc in one place along it, which is why a piece is held to
/// a quarter turn or less ([`ArcCapsule::MAX_HALF_ANGLE`]).
///
/// The ends are round, as a capsule's are: in a chain the next piece covers them.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde-serialize", derive(serde::Serialize, serde::Deserialize))]
pub struct ArcCapsule {
    /// The radius of the arc the spine follows (the bend's radius, to the rod's centre line).
    pub bend: Real,
    /// Half the angle the arc spans (radians), at most [`ArcCapsule::MAX_HALF_ANGLE`].
    pub half_angle: Real,
    /// The rod's own radius.
    pub radius: Real,
}

impl ArcCapsule {
    /// The most a piece may turn either side of its middle: a quarter turn in all.
    pub const MAX_HALF_ANGLE: Real = core::f64::consts::FRAC_PI_4 as Real;

    /// A rod of `radius` bent at `bend` through `angle` radians (clamped to a quarter turn).
    pub fn new(bend: Real, angle: Real, radius: Real) -> Self {
        Self { bend, half_angle: (angle * 0.5).clamp(0.0, Self::MAX_HALF_ANGLE), radius }
    }

    /// The spine's point at angle `phi`.
    pub fn spine(&self, phi: Real) -> Vector {
        Vector::new(self.bend * phi.cos(), self.bend * phi.sin(), 0.0)
    }

    /// The angle of the spine's point nearest `p`.
    pub fn nearest_angle(&self, p: Vector) -> Real {
        let h = self.half_angle;
        if p.x * p.x + p.y * p.y < Real::EPSILON * Real::EPSILON {
            // On the axis every point of the spine is as near; any will do.
            return 0.0;
        }
        let a = p.y.atan2(p.x);
        if a.abs() <= h {
            return a;
        }
        // Outside the span, the nearer end by angle round the circle is the nearer end.
        let to_pos = (a - h).rem_euclid(core::f64::consts::TAU as Real);
        let to_neg = (-h - a).rem_euclid(core::f64::consts::TAU as Real);
        if to_pos <= to_neg { h } else { -h }
    }

    /// The spine's point nearest `p`.
    pub fn nearest_on_spine(&self, p: Vector) -> Vector {
        self.spine(self.nearest_angle(p))
    }

    /// `p`'s signed distance to the surface (negative inside), and the outward direction there.
    pub fn signed_distance(&self, p: Vector) -> (Real, Vector) {
        let q = self.nearest_on_spine(p);
        let d = p - q;
        let len = d.length();
        let dir = if len > Real::EPSILON {
            d / len
        } else {
            // On the spine: straight out from the bend's middle.
            let r = Vector::new(q.x, q.y, 0.0);
            r.try_normalize().unwrap_or(Vector::X)
        };
        (len - self.radius, dir)
    }
}

impl PointQuery for ArcCapsule {
    fn project_local_point(&self, pt: Vector, solid: bool) -> PointProjection {
        let (dist, dir) = self.signed_distance(pt);
        let inside = dist <= 0.0;
        if inside && solid {
            return PointProjection::new(true, pt);
        }
        PointProjection::new(inside, pt - dir * dist)
    }

    fn project_local_point_and_get_feature(&self, pt: Vector) -> (PointProjection, FeatureId) {
        (self.project_local_point(pt, false), FeatureId::Face(0))
    }
}

impl RayCast for ArcCapsule {
    fn cast_local_ray_and_get_normal(
        &self,
        ray: &Ray,
        max_time_of_impact: Real,
        solid: bool,
    ) -> Option<RayIntersection> {
        // **Sphere tracing on the exact distance field.** Each step moves the ray by the distance
        // to the surface, which can never overshoot it; a torus's quartic is the closed form, and
        // this is that root found without one.
        let speed = ray.dir.length();
        if speed <= Real::EPSILON {
            return None;
        }
        let (d0, dir0) = self.signed_distance(ray.origin);
        if d0 <= 0.0 {
            if solid {
                return Some(RayIntersection::new(0.0, -dir0, FeatureId::Face(0)));
            }
            // From inside, march to where the ray leaves: step by the depth (a lower bound on the
            // way out along any direction) until the field turns positive, then refine.
            let mut t = 0.0;
            for _ in 0..128 {
                let (d, _) = self.signed_distance(ray.point_at(t));
                if d >= 0.0 {
                    break;
                }
                t += (-d).max(self.radius * 1.0e-3) / speed;
                if t > max_time_of_impact {
                    return None;
                }
            }
            let (_, n) = self.signed_distance(ray.point_at(t));
            return Some(RayIntersection::new(t, n, FeatureId::Face(0)));
        }
        let tol = (self.radius * 1.0e-5).max(Real::EPSILON * 16.0);
        let mut t = 0.0;
        for _ in 0..256 {
            let (d, n) = self.signed_distance(ray.point_at(t));
            if d < tol {
                return Some(RayIntersection::new(t, n, FeatureId::Face(0)));
            }
            t += d / speed;
            if t > max_time_of_impact {
                return None;
            }
            // Far past the whole shape and leaving it: no hit.
            let bound = self.bend + self.radius;
            let p = ray.point_at(t);
            if p.length() > 2.0 * bound + 1.0 && p.dot(ray.dir) > 0.0 {
                return None;
            }
        }
        None
    }
}

impl Shape for ArcCapsule {
    fn clone_dyn(&self) -> Box<dyn Shape> {
        Box::new(*self)
    }

    fn scale_dyn(&self, scale: Vector, _num_subdivisions: u32) -> Option<Box<dyn Shape>> {
        // An arc scaled unevenly is an ellipse's arc, which this is not.
        if (scale.x - scale.y).abs() > Real::EPSILON || (scale.x - scale.z).abs() > Real::EPSILON {
            return None;
        }
        let k = scale.x.abs();
        Some(Box::new(Self { bend: self.bend * k, half_angle: self.half_angle, radius: self.radius * k }))
    }

    fn compute_local_aabb(&self) -> Aabb {
        let h = self.half_angle;
        let mut lo = Vector::splat(Real::INFINITY);
        let mut hi = Vector::splat(Real::NEG_INFINITY);
        // The spine's extremes: its ends, and every axis direction it spans.
        let quarter = core::f64::consts::FRAC_PI_2 as Real;
        for phi in [-h, h, 0.0, quarter, -quarter, 2.0 * quarter] {
            if phi.abs() <= h {
                let p = self.spine(phi);
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        let r = Vector::splat(self.radius);
        Aabb::new(lo - r, hi + r)
    }

    fn compute_local_bounding_sphere(&self) -> BoundingSphere {
        self.compute_local_aabb().bounding_sphere()
    }

    /// The rod between its two end faces (a torus's sector), not its round ends: in a chain those
    /// are the next piece's, and counted here they would be counted twice.
    fn mass_properties(&self, density: Real) -> MassProperties {
        let (b, r, h) = (self.bend, self.radius, self.half_angle);
        let volume = core::f64::consts::PI as Real * r * r * b * 2.0 * h;
        let mass = density * volume;
        if mass <= 0.0 {
            return MassProperties::new(Vector::ZERO, 0.0, Vector::ZERO);
        }
        // Summed over the solid: along the arc, and over each cross-section's disc in polar steps,
        // each sample weighted by its share of the volume (a ring further out is longer).
        const ALONG: usize = 48;
        const RINGS: usize = 8;
        const ROUND: usize = 24;
        let dphi = 2.0 * h / ALONG as Real;
        let dr = r / RINGS as Real;
        let dth = core::f64::consts::TAU as Real / ROUND as Real;
        let mut m = 0.0;
        let mut first = Vector::ZERO;
        let mut second = Matrix::ZERO;
        for i in 0..ALONG {
            let phi = -h + (i as Real + 0.5) * dphi;
            let (s, c) = phi.sin_cos();
            let out = Vector::new(c, s, 0.0);
            for j in 0..RINGS {
                let rho = (j as Real + 0.5) * dr;
                for k in 0..ROUND {
                    let th = (k as Real + 0.5) * dth;
                    let (st, ct) = th.sin_cos();
                    let reach = b + rho * ct;
                    let p = out * reach + Vector::Z * (rho * st);
                    let dv = reach * dphi * rho * dr * dth;
                    m += dv;
                    first += p * dv;
                    second += Matrix::from_cols(p * p.x, p * p.y, p * p.z) * dv;
                }
            }
        }
        let com = first / m;
        // The inertia about the origin, then moved to the centre of mass.
        let trace = second.x_axis.x + second.y_axis.y + second.z_axis.z;
        let about_origin = (Matrix::IDENTITY * trace - second) * (mass / m);
        let shift = (Matrix::IDENTITY * com.length_squared() - Matrix::from_cols(com * com.x, com * com.y, com * com.z)) * mass;
        MassProperties::with_inertia_matrix(com, mass, about_origin - shift)
    }

    fn shape_type(&self) -> ShapeType {
        ShapeType::Custom
    }

    fn as_typed_shape(&self) -> TypedShape<'_> {
        TypedShape::Custom(self)
    }

    fn ccd_thickness(&self) -> Real {
        self.radius
    }

    fn ccd_angular_thickness(&self) -> Real {
        core::f64::consts::FRAC_PI_2 as Real
    }

    fn is_convex(&self) -> bool {
        false
    }

    fn feature_normal_at_point(&self, _subshape: crate::shape::SubShapeId, _feature: FeatureId, point: Vector) -> Option<Vector> {
        Some(self.signed_distance(point).1)
    }

    fn compute_swept_aabb(&self, start: &Pose, end: &Pose) -> Aabb {
        self.compute_aabb(start).merged(&self.compute_aabb(end))
    }
}

/// **The nearest the spine of `arc` comes to `other`**, which sits at `pos12` in the arc's frame:
/// the spine's angle there, the signed distance from that spine point to `other`'s surface
/// (negative inside it), the unit direction from the spine toward `other`, the point on `other`
/// (in `other`'s frame) and its feature.
///
/// Sampled along the arc, then refined by golden section about the best sample. The distance from
/// a moving point on a short arc to a shape is one valley along it for anything the arc meets once,
/// which a quarter turn or less of rod against one part does.
pub fn arc_nearest(arc: &ArcCapsule, pos12: &Pose, other: &dyn Shape) -> (Real, Real, Vector, Vector, FeatureId) {
    arc_nearest_within(arc, pos12, other, Real::INFINITY).expect("nothing is beyond an infinite reach")
}

/// [`arc_nearest`], or `None` as soon as it is sure the spine comes no nearer the other shape than `reach`: after the
/// samples, the spine moving at most `bend` per radian, no point between two of them can be nearer than the nearer less
/// `bend · step / 2`. A miss — most of what a piece lying on a mesh is put against — costs the samples alone (2026-11-30:
/// 1.8 µs a triangle where a capsule took 0.3, and coils lying on the ground tripled the narrow phase).
pub fn arc_nearest_within(arc: &ArcCapsule, pos12: &Pose, other: &dyn Shape, reach: Real) -> Option<(Real, Real, Vector, Vector, FeatureId)> {
    let probe = |phi: Real| {
        let p = arc.spine(phi);
        let local = pos12.inverse_transform_point(p);
        let (proj, fid) = other.project_local_point_and_get_feature(local);
        let q = pos12.transform_point(proj.point);
        let d = q - p;
        let len = d.length();
        let mut dir = if len > Real::EPSILON {
            d / len
        } else {
            // Touching exactly: out of the bend, the way the rod's surface faces there.
            Vector::new(p.x, p.y, 0.0).try_normalize().unwrap_or(Vector::X)
        };
        let mut dist = len;
        if proj.is_inside {
            dist = -dist;
            dir = -dir;
        }
        (dist, dir, proj.point, fid)
    };
    let h = arc.half_angle;
    // Seven along a quarter turn at most, so the right valley is found on anything that meets the arc once (why a piece is
    // held to a quarter turn), then a golden section in it to 10 µm along the arc: the gap is flat at its least, so that
    // is far finer than it needs to be, and a dozen or so projections where thirty-seven were (2026-11-30: coils lying on
    // the ground doubled the narrow phase on Jelly).
    const SAMPLES: usize = 7;
    let step = 2.0 * h / (SAMPLES - 1) as Real;
    let mut best = (0, Real::INFINITY);
    for i in 0..SAMPLES {
        let d = probe(-h + i as Real * step).0;
        if d < best.1 {
            best = (i, d);
        }
    }
    if best.1 - arc.bend * step * 0.5 > reach {
        return None;
    }
    let centre = -h + best.0 as Real * step;
    let (mut a, mut b) = ((centre - step).max(-h), (centre + step).min(h));
    const GOLD: Real = 0.618_034;
    let mut x1 = b - GOLD * (b - a);
    let mut x2 = a + GOLD * (b - a);
    let (mut f1, mut f2) = (probe(x1).0, probe(x2).0);
    let tolerance = 1.0e-5 / arc.bend.max(Real::EPSILON);
    for _ in 0..24 {
        if b - a < tolerance {
            break;
        }
        if f1 <= f2 {
            b = x2;
            x2 = x1;
            f2 = f1;
            x1 = b - GOLD * (b - a);
            f1 = probe(x1).0;
        } else {
            a = x1;
            x1 = x2;
            f1 = f2;
            x2 = a + GOLD * (b - a);
            f2 = probe(x2).0;
        }
    }
    let mut phi = 0.5 * (a + b);
    // The sampled best can beat the refined one where the valley is flat to rounding.
    if best.1 < probe(phi).0 {
        phi = centre;
    }
    let (dist, dir, point2, fid2) = probe(phi);
    Some((phi, dist, dir, point2, fid2))
}

/// A packed id for one of an arc capsule's contact points: its nearest, or one of its ends.
pub(crate) fn arc_contact_feature(i: u32) -> PackedFeatureId {
    PackedFeatureId::face(i)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::{DefaultQueryDispatcher, PersistentQueryDispatcher, QueryDispatcher};
    use crate::shape::{Ball, Cuboid};

    fn ring_piece() -> ArcCapsule {
        ArcCapsule::new(0.1, core::f64::consts::FRAC_PI_2 as Real, 0.012)
    }

    #[test]
    fn a_point_projects_onto_the_bent_surface() {
        let arc = ring_piece();
        // Straight out from the middle of the bend, and on the inside of it.
        let out = arc.project_local_point(Vector::new(0.2, 0.0, 0.0), false);
        assert!((out.point - Vector::new(0.112, 0.0, 0.0)).length() < 1e-5, "{:?}", out.point);
        let inside = arc.project_local_point(Vector::new(0.05, 0.0, 0.0), false);
        assert!((inside.point - Vector::new(0.088, 0.0, 0.0)).length() < 1e-5, "{:?}", inside.point);
        assert!(!inside.is_inside);
        // Past an end: onto the round end.
        let past = arc.project_local_point(Vector::new(0.0, -0.1, 0.0), false);
        let end = arc.spine(-arc.half_angle);
        assert!(((past.point - end).length() - 0.012).abs() < 1e-5);
    }

    #[test]
    fn a_ray_meets_the_bend_where_its_surface_is() {
        let arc = ring_piece();
        let ray = Ray::new(Vector::new(1.0, 0.0, 0.0), Vector::NEG_X);
        let hit = arc.cast_local_ray_and_get_normal(&ray, 10.0, true).unwrap();
        assert!((hit.time_of_impact - (1.0 - 0.112)).abs() < 1e-4, "{}", hit.time_of_impact);
        assert!((hit.normal - Vector::X).length() < 1e-3);
        // Down through the middle of the ring misses it.
        let ray = Ray::new(Vector::new(0.0, 0.0, 1.0), Vector::NEG_Z);
        assert!(arc.cast_local_ray_and_get_normal(&ray, 10.0, true).is_none());
    }

    #[test]
    fn its_mass_is_the_torus_sectors() {
        let arc = ring_piece();
        let mp = arc.mass_properties(1000.0);
        let (b, r, h) = (arc.bend, arc.radius, arc.half_angle);
        let volume = core::f64::consts::PI as Real * r * r * b * 2.0 * h;
        assert!((mp.mass() - 1000.0 * volume).abs() < 1e-6);
        // The centroid of a torus's sector (a solid ring's slice): (b + r²/4b)·sin h / h out along X.
        let x = (b + r * r / (4.0 * b)) * h.sin() / h;
        assert!((mp.local_com.x - x).abs() < 1e-4 * b, "{} vs {}", mp.local_com.x, x);
        assert!(mp.local_com.y.abs() < 1e-6 && mp.local_com.z.abs() < 1e-6);
    }

    /// **A miss is told after the samples, and a near one is not cut short** (`arc_nearest_within`): a triangle under the
    /// piece but half a metre below it is out of a 2 cm reach, and one just under it gives what the whole search gives.
    #[test]
    fn a_miss_is_told_early_and_a_touch_is_found_whole() {
        use crate::shape::Triangle;
        let arc = ring_piece();
        let tri = |y: Real| Triangle::new(Vector::new(-0.3, y, -0.3), Vector::new(0.4, y, -0.3), Vector::new(0.0, y, 0.4));
        let pos = Pose::IDENTITY;
        assert!(arc_nearest_within(&arc, &pos, &tri(-0.5), arc.radius + 0.02).is_none());
        let near = tri(-0.02);
        let whole = arc_nearest(&arc, &pos, &near);
        let within = arc_nearest_within(&arc, &pos, &near, arc.radius + 0.02).expect("in reach");
        assert!((whole.1 - within.1).abs() < 1e-9 && (whole.0 - within.0).abs() < 1e-9, "{whole:?} vs {within:?}");
    }

    #[test]
    fn a_ball_inside_the_bend_touches_its_inner_side() {
        // A ball sitting in the ring's middle, nearly touching the inside of the bend.
        let arc = ring_piece();
        let ball = Ball::new(0.08);
        let pos12 = Pose::from_translation(Vector::new(0.005, 0.0, 0.0));
        let c = DefaultQueryDispatcher.contact(&pos12, &arc, &ball, 0.01).unwrap().unwrap();
        // The bend's middle is the nearest of it, its spine 0.095 from the ball's centre.
        assert!((c.dist - (0.095 - 0.012 - 0.08)).abs() < 1e-5, "{}", c.dist);
        // Out from the middle of the bend, to within a tenth of a degree: centred like this the gap is flat to rounding
        // along the arc, so where along it the search settles is within a milliradian, not exact.
        assert!((c.normal1 - Vector::NEG_X).length() < 2e-3, "{:?}", c.normal1);
    }

    #[test]
    fn a_ring_piece_resting_on_a_box_touches_it_along_its_length() {
        // The piece lying flat on a box top: one manifold, its points along the arc.
        let arc = ring_piece();
        let slab = Cuboid::new(Vector::new(1.0, 1.0, 0.1));
        let pos12 = Pose::from_translation(Vector::new(0.0, 0.0, -0.1 - 0.012 + 0.001));
        let mut manifolds: alloc::vec::Vec<crate::query::ContactManifold<(), ()>> = alloc::vec::Vec::new();
        DefaultQueryDispatcher
            .contact_manifolds(&pos12, &arc, &slab, 0.01, &mut manifolds, &mut None)
            .unwrap();
        assert_eq!(manifolds.len(), 1);
        let m = &manifolds[0];
        assert!(m.points.len() >= 2, "{} points", m.points.len());
        for p in &m.points {
            assert!((p.dist + 0.001).abs() < 1e-4, "{}", p.dist);
        }
        assert!((m.local_n1 - Vector::NEG_Z).length() < 1e-3);
    }

    #[test]
    fn a_box_cast_at_the_bend_stops_at_its_surface() {
        let arc = ring_piece();
        let cube = Cuboid::new(Vector::splat(0.05));
        // From 1 m out along X, moving toward the bend's middle at 1 m/s.
        let pos12 = Pose::from_translation(Vector::new(1.0, 0.0, 0.0));
        let hit = DefaultQueryDispatcher
            .cast_shapes(&pos12, Vector::NEG_X, &arc, &cube, crate::query::ShapeCastOptions::with_max_time_of_impact(5.0))
            .unwrap()
            .unwrap();
        assert!((hit.time_of_impact - (1.0 - 0.05 - 0.112)).abs() < 1e-4, "{}", hit.time_of_impact);
    }

    #[test]
    fn two_rings_linked_touch_where_they_pass() {
        // A second piece through the first's middle, at right angles, its spine passing 0.02 inside
        // the first's: the rods (0.012 each) overlap by 0.004.
        let a = ring_piece();
        let b = ring_piece();
        let pos12 = Pose::from_parts(Vector::new(0.1 - 0.02 - 0.1, 0.0, 0.0), crate::math::Rotation::from_rotation_x(core::f64::consts::FRAC_PI_2 as Real));
        let c = DefaultQueryDispatcher.contact(&pos12, &a, &b, 0.01).unwrap().unwrap();
        assert!((c.dist - (0.02 - 0.024)).abs() < 1e-4, "{}", c.dist);
    }
}
