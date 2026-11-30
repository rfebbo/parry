use crate::math::{Pose, Real, Vector};
use crate::query::{Contact, ContactManifold, TrackedContact};
use crate::shape::{arc_capsule::arc_contact_feature, arc_nearest, ArcCapsule, Shape};

/// Which of the two shapes is an [`ArcCapsule`], if either is, and the other with the pose that
/// puts it in the arc's frame. `flipped` when the arc is the second.
pub fn arc_capsule_pair<'a>(
    pos12: &Pose,
    shape1: &'a dyn Shape,
    shape2: &'a dyn Shape,
) -> Option<(&'a ArcCapsule, &'a dyn Shape, Pose, bool)> {
    if let Some(arc) = shape1.as_shape::<ArcCapsule>() {
        Some((arc, shape2, *pos12, false))
    } else {
        shape2.as_shape::<ArcCapsule>().map(|arc| (arc, shape1, pos12.inverse(), true))
    }
}

/// The contact between an arc capsule and any shape that projects points onto itself, within
/// `prediction`: at the spine's nearest approach to it ([`arc_nearest`]). `None` beyond it.
pub fn contact_arc_capsule_shape(pos12: &Pose, shape1: &dyn Shape, shape2: &dyn Shape, prediction: Real) -> Option<Option<Contact>> {
    let (arc, other, pos, flipped) = arc_capsule_pair(pos12, shape1, shape2)?;
    let (phi, dist, dir, point2, _) = arc_nearest(arc, &pos, other);
    let gap = dist - arc.radius;
    if gap > prediction {
        return Some(None);
    }
    let point1 = arc.spine(phi) + dir * arc.radius;
    let normal2 = pos.inverse_transform_vector(-dir);
    let contact = Contact::new(point1, point2, dir, normal2, gap);
    Some(Some(if flipped { contact.flipped() } else { contact }))
}

/// **The contact manifold between an arc capsule and another shape** (one leaf of a pair: the
/// composite dispatch has already split compounds, meshes and height fields into their parts).
///
/// Its nearest point ([`arc_nearest`]), and also each end of the arc where the end is within
/// `prediction` too and faces the same way — so a piece lying along a surface (a ring flat on a
/// table) stands on its length, not balanced on one point. All share one normal, as a manifold's
/// points must. Returns `false` when neither shape is an arc capsule.
pub fn contact_manifold_arc_capsule_shape<ManifoldData, ContactData>(
    pos12: &Pose,
    shape1: &dyn Shape,
    shape2: &dyn Shape,
    prediction: Real,
    manifold: &mut ContactManifold<ManifoldData, ContactData>,
) -> bool
where
    ContactData: Default + Copy,
{
    let Some((arc, other, pos, flipped)) = arc_capsule_pair(pos12, shape1, shape2) else {
        return false;
    };
    // A piece's box takes in the empty middle of its bend, so lying on a mesh it is put against every triangle under that
    // box, most of them nowhere near the rod itself: those are told apart after the samples ([`arc_nearest_within`]).
    let Some((phi, dist, dir, point2, fid2)) = crate::shape::arc_capsule::arc_nearest_within(arc, &pos, other, arc.radius + prediction) else {
        manifold.clear();
        return true;
    };
    let gap = dist - arc.radius;
    if gap > prediction {
        manifold.clear();
        return true;
    }
    let mut found: [Option<(Vector, Vector, Real, u32, crate::shape::FeatureId)>; 3] = [None; 3];
    found[0] = Some((arc.spine(phi) + dir * arc.radius, point2, gap, 0, fid2));
    // The ends, where they are as near and face as the nearest does.
    let h = arc.half_angle;
    for (slot, end) in [(1usize, -h), (2usize, h)] {
        if (end - phi).abs() < 0.3 * h.max(Real::EPSILON) {
            continue;
        }
        let p = arc.spine(end);
        let local = pos.inverse_transform_point(p);
        let (proj, fid) = other.project_local_point_and_get_feature(local);
        let q = pos.transform_point(proj.point);
        let d = q - p;
        let len = d.length();
        if len <= Real::EPSILON {
            continue;
        }
        let (mut e_dist, mut e_dir) = (len, d / len);
        if proj.is_inside {
            e_dist = -e_dist;
            e_dir = -e_dir;
        }
        let e_gap = e_dist - arc.radius;
        if e_gap <= prediction && e_dir.dot(dir) > 0.98 {
            found[slot] = Some((p + dir * arc.radius, proj.point, e_gap, slot as u32, fid));
        }
    }
    let normal2 = pos.inverse_transform_vector(-dir);
    let points: alloc::vec::Vec<TrackedContact<ContactData>> = found
        .iter()
        .flatten()
        .map(|(p1, p2, d, i, fid)| TrackedContact::flipped(*p1, *p2, arc_contact_feature(*i), (*fid).into(), *d, flipped))
        .collect();
    if manifold.points.len() == points.len() {
        // The same points as last time: keep their warm-start impulses.
        for (old, new) in manifold.points.iter_mut().zip(points) {
            old.copy_geometry_from(new);
        }
    } else {
        manifold.clear();
        manifold.points.extend(points);
    }
    if flipped {
        manifold.local_n1 = normal2;
        manifold.local_n2 = dir;
    } else {
        manifold.local_n1 = dir;
        manifold.local_n2 = normal2;
    }
    true
}

