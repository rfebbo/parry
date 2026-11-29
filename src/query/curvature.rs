//! **How a shape's surface curves where it touches something**, for a solver that keeps one
//! contact for a whole time step and wants to know how the true gap changes as the bodies turn.
//!
//! A contact is found once a step. Within it the solver moves the two touching points with their
//! bodies and measures the gap along the step's normal, which is right for flat faces and wrong for
//! a body rolling on a curved one: a ring turning on a bar carries its material point off the bar
//! while the real touching point moves round, so the true gap shrinks by a term in the square of
//! the turn that the material points never see. Given each surface's curvature at the contact, that
//! term is known (see avian's contact solver), so this reports it.

use crate::math::{Real, Vector};
use crate::shape::{ArcCapsule, ExtrudedProfile, Shape, TypedShape};

/// A surface's curvature at a point: `k1` along `dir` and `k2` along `normal × dir`, in the
/// shape's frame, each `1 / radius`, **positive where the surface bulges out** (a ball), negative
/// where it is hollow (the inside of a ring), zero where it is straight (along a cylinder).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SurfaceCurvature {
    /// The first principal direction, a unit vector in the tangent plane.
    pub dir: Vector,
    /// The curvature along `dir`.
    pub k1: Real,
    /// The curvature across `dir` (along `normal × dir`).
    pub k2: Real,
    /// How far along the surface from the point these curvatures hold: to the seam where a capsule's
    /// cap meets its side, a cylinder's side its rim. `Real::MAX` where nothing is near.
    pub reach: Real,
}

impl SurfaceCurvature {
    /// A flat face. `normal` is the face's normal; the direction is any one across it.
    pub fn flat(normal: Vector) -> Self {
        Self { dir: normal.any_orthonormal_vector(), k1: 0.0, k2: 0.0, reach: Real::MAX }
    }

    /// A sphere of `radius`.
    pub fn sphere(normal: Vector, radius: Real) -> Self {
        Self { dir: normal.any_orthonormal_vector(), k1: 1.0 / radius, k2: 1.0 / radius, reach: Real::MAX }
    }

    /// A cylinder of `radius` round `axis`: straight along it, round across it.
    pub fn cylinder(axis: Vector, radius: Real) -> Self {
        Self { dir: axis, k1: 0.0, k2: 1.0 / radius, reach: Real::MAX }
    }

    /// The same, holding only `reach` from the point.
    pub fn within(mut self, reach: Real) -> Self {
        self.reach = reach.max(0.0);
        self
    }
}

/// How near a normal must be to a face's for the point to be on the face rather than an edge.
const FACE_COS: Real = 1.0 - 1.0e-4;

/// **The curvature of `shape`'s surface at `point`**, where its outward normal is `normal` (both
/// in the shape's frame, as a contact manifold reports them). `None` where it is not known or not
/// finite: an edge or a corner (sharp, so the material point is the touching point and nothing
/// needs correcting), a composite (ask its part), and any shape not listed here.
///
/// Ball, cuboid, capsule, cylinder, triangle, half-space, [`ExtrudedProfile`] (its round arcs, its
/// straight edges and its caps) and [`ArcCapsule`] (a torus: round across the rod, and along it
/// bulging on the outside of the bend and hollow on the inside).
pub fn surface_curvature(shape: &dyn Shape, point: Vector, normal: Vector) -> Option<SurfaceCurvature> {
    if let Some(arc) = shape.as_shape::<ArcCapsule>() {
        return arc_capsule_curvature(arc, point, normal);
    }
    if let Some(profile) = shape.as_shape::<ExtrudedProfile>() {
        return extruded_profile_curvature(profile, point, normal);
    }
    match shape.as_typed_shape() {
        TypedShape::Ball(ball) => Some(SurfaceCurvature::sphere(normal, ball.radius)),
        TypedShape::Cuboid(_) => {
            let n = normal.abs();
            (n.max_element() > FACE_COS).then(|| SurfaceCurvature::flat(normal))
        }
        TypedShape::Triangle(tri) => {
            let face = tri.normal()?;
            (face.dot(normal).abs() > FACE_COS).then(|| SurfaceCurvature::flat(normal))
        }
        TypedShape::HalfSpace(_) => Some(SurfaceCurvature::flat(normal)),
        TypedShape::Capsule(capsule) => {
            let (a, b) = (capsule.segment.a, capsule.segment.b);
            let axis = b - a;
            let len2 = axis.length_squared();
            let t = if len2 > Real::EPSILON { (point - a).dot(axis) / len2 } else { 0.0 };
            let across = normal.dot(axis).abs() < 1.0e-3 * len2.sqrt();
            let len = len2.sqrt();
            if t > 1.0e-4 && t < 1.0 - 1.0e-4 && across {
                Some(SurfaceCurvature::cylinder(axis / len, capsule.radius).within(t.min(1.0 - t) * len))
            } else if across {
                // Where the side meets a cap — a capsule lying flat touches here — the surface is straight on one
                // side and round on the other, so it has no one curvature: as an edge, nothing to correct.
                None
            } else {
                // On a cap, as far as the seam: the arc from the point to the side.
                let past = (normal.dot(axis) / len).abs().min(1.0).asin();
                Some(SurfaceCurvature::sphere(normal, capsule.radius).within(capsule.radius * past))
            }
        }
        TypedShape::Cylinder(cylinder) => {
            if normal.y.abs() > FACE_COS {
                Some(SurfaceCurvature::flat(normal))
            } else if normal.y.abs() < 1.0e-3 {
                Some(SurfaceCurvature::cylinder(Vector::Y, cylinder.radius).within(cylinder.half_height - point.y.abs()))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// A torus where the rod runs between its ends, a sphere round each end.
fn arc_capsule_curvature(arc: &ArcCapsule, point: Vector, normal: Vector) -> Option<SurfaceCurvature> {
    let phi = arc.nearest_angle(point);
    let along = Vector::new(-phi.sin(), phi.cos(), 0.0);
    let off = point - arc.spine(phi);
    if phi.abs() >= arc.half_angle - 1.0e-6 && off.dot(along).abs() > 1.0e-3 * off.length().max(Real::EPSILON) {
        let past = (off.dot(along) / off.length()).abs().min(1.0).asin();
        return Some(SurfaceCurvature::sphere(normal, arc.radius).within(arc.radius * past));
    }
    // Along the rod the surface is a circle round the bend's axis (Z) through the point; its
    // curvature, seen along the normal, is the normal's share of the way out from that axis over
    // the point's distance from it: 1/(R + r) on the outside, -1/(R - r) on the inside.
    let rho = (point.x * point.x + point.y * point.y).sqrt();
    if rho <= Real::EPSILON {
        return None;
    }
    let out = Vector::new(phi.cos(), phi.sin(), 0.0);
    // To the arc's end. In a chain the next piece goes on from there, so this is conservative.
    let reach = (arc.half_angle - phi.abs()) * rho;
    Some(SurfaceCurvature { dir: along, k1: normal.dot(out) / rho, k2: 1.0 / arc.radius, reach })
}

/// Its caps are flat; its sides are round on an arc and flat on a straight edge.
fn extruded_profile_curvature(profile: &ExtrudedProfile, point: Vector, normal: Vector) -> Option<SurfaceCurvature> {
    if normal.y.abs() > FACE_COS {
        return Some(SurfaceCurvature::flat(normal));
    }
    if normal.y.abs() > 1.0e-3 {
        return None; // a cap's rim
    }
    let (px, pz) = (point.x, point.z);
    for arc in &profile.arcs {
        let (dx, dz) = (px - arc.center.x, pz - arc.center.y);
        let d = (dx * dx + dz * dz).sqrt();
        if (d - arc.radius).abs() <= 1.0e-3 * arc.radius + 1.0e-5 && (dx * normal.x + dz * normal.z) > FACE_COS * d {
            return Some(SurfaceCurvature::cylinder(Vector::Y, arc.radius).within(profile.half_depth - point.y.abs()));
        }
    }
    // A straight edge whose outward normal this is.
    let n = profile.profile.len();
    if n >= 2 {
        let mid = profile.profile.iter().fold((0.0, 0.0), |s, v| (s.0 + v.x, s.1 + v.y));
        let mid = (mid.0 / n as Real, mid.1 / n as Real);
        for i in 0..n {
            let (a, b) = (profile.profile[i], profile.profile[(i + 1) % n]);
            let (ex, ez) = (b.x - a.x, b.y - a.y);
            let len = (ex * ex + ez * ez).sqrt();
            if len <= Real::EPSILON {
                continue;
            }
            let (mut nx, mut nz) = (ez / len, -ex / len);
            if (a.x - mid.0) * nx + (a.y - mid.1) * nz < 0.0 {
                (nx, nz) = (-nx, -nz);
            }
            if nx * normal.x + nz * normal.z > FACE_COS {
                return Some(SurfaceCurvature::flat(normal));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::{Ball, Capsule, Cuboid};

    #[test]
    fn a_ring_is_hollow_inside_and_round_outside() {
        let arc = ArcCapsule::new(0.1, 0.5, 0.01);
        let inner = surface_curvature(&arc, Vector::new(0.09, 0.0, 0.0), -Vector::X).unwrap();
        assert!((inner.k1 + 1.0 / 0.09).abs() < 1.0e-3, "{inner:?}");
        assert!((inner.k2 - 100.0).abs() < 1.0e-3);
        assert!(inner.dir.dot(Vector::Y).abs() > 0.999);
        let outer = surface_curvature(&arc, Vector::new(0.11, 0.0, 0.0), Vector::X).unwrap();
        assert!((outer.k1 - 1.0 / 0.11).abs() < 1.0e-3, "{outer:?}");
        let top = surface_curvature(&arc, Vector::new(0.1, 0.0, 0.01), Vector::Z).unwrap();
        assert!(top.k1.abs() < 1.0e-4, "the top of the tube is straight round the bend: {top:?}");
        let end = arc.spine(0.5) + Vector::new(-(0.5 as Real).sin(), (0.5 as Real).cos(), 0.0) * 0.01;
        let cap = surface_curvature(&arc, end, (end - arc.spine(0.5)) / 0.01).unwrap();
        assert!((cap.k1 - 100.0).abs() < 1.0e-2 && (cap.k2 - 100.0).abs() < 1.0e-2, "{cap:?}");
    }

    #[test]
    fn the_primitives_curve_as_they_should() {
        let ball = surface_curvature(&Ball::new(0.5), Vector::Y * 0.5, Vector::Y).unwrap();
        assert_eq!((ball.k1, ball.k2), (2.0, 2.0));
        assert!(surface_curvature(&Cuboid::new(Vector::ONE), Vector::Y, Vector::Y).is_some());
        let corner = Vector::ONE.normalize();
        assert!(surface_curvature(&Cuboid::new(Vector::ONE), Vector::ONE, corner).is_none());
        let side = surface_curvature(&Capsule::new_y(1.0, 0.25), Vector::X * 0.25, Vector::X).unwrap();
        assert_eq!((side.k1, side.k2), (0.0, 4.0));
        assert!(side.dir.dot(Vector::Y).abs() > 0.999);
        let seam = surface_curvature(&Capsule::new_y(1.0, 0.25), Vector::new(0.25, 1.0, 0.0), Vector::X);
        assert!(seam.is_none(), "where the side meets the cap: {seam:?}");
        let n = Vector::new(1.0, 0.1, 0.0).normalize();
        let near_seam = surface_curvature(&Capsule::new_y(1.0, 0.25), Vector::Y + n * 0.25, n).unwrap();
        assert!((near_seam.reach - 0.25 * (0.1f32 as Real).atan()).abs() < 1.0e-4, "{near_seam:?}");
        let cap = surface_curvature(&Capsule::new_y(1.0, 0.25), Vector::Y * 1.25, Vector::Y).unwrap();
        assert_eq!((cap.k1, cap.k2), (4.0, 4.0));
        let bar = surface_curvature(&ExtrudedProfile::round(0.02, 0.5), Vector::Z * 0.02, Vector::Z).unwrap();
        assert!((bar.k2 - 50.0).abs() < 1.0e-3 && bar.k1 == 0.0, "{bar:?}");
        let cap = surface_curvature(&ExtrudedProfile::round(0.02, 0.5), Vector::Y * 0.5, Vector::Y).unwrap();
        assert_eq!((cap.k1, cap.k2), (0.0, 0.0));
        let square = ExtrudedProfile::regular(0.1, 4, 0.5);
        let n = Vector::new(1.0, 0.0, 1.0).normalize();
        assert!(surface_curvature(&square, n * 0.07, n).is_some(), "a square bar's side is flat");
    }
}
