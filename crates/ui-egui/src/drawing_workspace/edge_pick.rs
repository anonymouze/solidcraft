//! Picking a line in a drawing view, shared by the Drawing tools that pick one (Dimension, Balloon,
//! Center Mark, Center Line): what is under the pointer ([`pick`]), shaded before the click and looked up once
//! for each place the pointer rests ([`hovered`]), and how the drawing commands name it
//! ([`Picked::edge`]). One tool is in hand at a time, so they share the one hover.
use cad_values::{Seg2, Vec2};
use serde_json::{Value, json};
use solidcraft_engine::cmd::DrawingOutline;
use solidcraft_engine::{
    doc::drawing::dimension::{EdgePick, RoundFace},
    drawing_dimension_paper::Turn,
    drawing_scene,
    drawing_view::SectionPick,
    geom::{Seg2Geom, Vec2Geom},
};
use solidcraft_kernel::hlr::Source;
use solidcraft_theme::Tokens;

use crate::{SolveApp, drawing_sheet_page::OnScreen};

/// How far the pointer moves on paper, in screen points, before what is under it is looked up again
/// (and the Dimension tool's preview laid out again).
pub(super) const RELAYOUT_PX: f64 = 1.0;

/// What a click would pick where the pointer is, looked up once for each place the pointer rests:
/// it is shaded before the click, as a sketch shades the curve under the pointer.
pub(super) struct Hover {
    sheet: u64,
    revision: u64,
    /// The sheet as drawn when it was picked ([`drawing_scene::drawn_serial`]): a view drawn again
    /// since, as Update draws a held drawing's, may show other lines there.
    drawn: u64,
    at: Vec2,
    hit: Option<(u64, Picked)>,
}

/// A line picked on a view: what drew it, how the drawing commands name that, and its shape on
/// paper.
#[derive(Clone, Debug)]
pub(crate) struct Picked {
    pub(super) body: String,
    pub(super) of: Of,
    pub(super) path: Vec<u64>,
    pub(super) shape: Shape,
    /// Its stroke on paper, as the view drew it when it was picked: the draft ends with the
    /// revision, so it never outlives a moved view.
    pub(super) stroke: Vec<Seg2>,
    /// How far its view is turned on the sheet, which `shape` and `stroke` are drawn with.
    pub(super) turn: Turn,
    /// For an outline, the cylinder its face lies on as the view shows it and which of its
    /// silhouettes the stroke is, read once at the click ([`with_outline`]); none for an edge, a
    /// hover, or a face on no cylinder.
    pub(super) outline: Option<DrawingOutline>,
    /// For an outline, the surface its face lies on, read off the face of the model its view draws
    /// once at the click ([`with_outline`]): what one outline measures (the Dimension tool's
    /// `outline_kind`). An outline whose face is on another surface (a torus) is not picked. None for
    /// an edge, a hover, or a face that couldn't be read, which goes on as a cylinder's so the engine
    /// says why.
    pub(super) round: Option<RoundFace>,
    /// For an outline, its face's two round edges by their index among the body's edges (a whole
    /// cylinder's rims, a rounded corner's end arcs), read once at the click ([`with_outline`]):
    /// the outline's own length runs between their centres. None for an edge, a hover, or a face
    /// without exactly two.
    pub(super) ends: Option<[usize; 2]>,
    /// On a section view, what the line is on the model, read at the pick
    /// ([`solidcraft_engine::cmd::drawing_picked_on_section`]): a section draws each body's cut,
    /// whose edges and faces are numbered among its own, so the line is named by this. None on
    /// any other view.
    pub(super) section: Option<SectionPick>,
}

/// What drew a picked line: an edge of the body, or the outline (silhouette) of its curved face, by
/// their index among the body's edges or faces. A cylinder seen side on shows two outline lines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Of {
    Edge(usize),
    Outline(usize),
}

/// What a picked edge is on paper, read from the stroke the view draws for it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Shape {
    /// A line from one end to the other.
    Straight([Vec2; 2]),
    /// A circle or an arc about its centre: drawn as arcs, or as short lines that all lie on one
    /// circle.
    Round(Vec2),
    /// Neither: a spline, or an ellipse a tilted circle makes.
    Other,
}

/// What a stroke drawn on paper is: one line (its pieces on one line, as hidden-line removal
/// splits it), a circle or an arc, or something else.
///
/// An edge the kernel holds as a spline is drawn as short lines even where it lies on a circle on
/// paper, such as where two fillets meet, seen along one fillet's axis (#25975). It is round here
/// too when the kernel finds the ends of its lines on one circle, to a millionth of one more than
/// the stroke's span, and none of the lines longer than the radius (`planar::lines_on_circle`): a few lines
/// meeting at corners are no arc. The engine measures its radius when it bounds a cylinder the
/// view looks along (`cylinder_edge_projection`) or keeps to the circle its ends and end
/// directions give (`end_tangent_circle_projection`), and says why not otherwise. A stroke that
/// keeps to a circle only more loosely, such as a variable fillet's end (#26625), is no circle
/// here: a click on it asks the engine (the Dimension tool's `measured_round`).
pub(crate) fn shape_of(path: &[Seg2]) -> Shape {
    let mut ends: Vec<Vec2> = Vec::new();
    let mut centre = None;
    for seg in path {
        match *seg {
            Seg2::Line { a, b } => ends.extend([a, b]),
            Seg2::Arc { center, .. } => centre = Some(center),
            _ => return Shape::Other,
        }
    }
    if let Some(centre) = centre {
        return if ends.is_empty() { Shape::Round(centre) } else { Shape::Other };
    }
    let (Some(first), Some(last)) = (ends.first().copied(), ends.last().copied()) else { return Shape::Other };
    let len = first.dist(last);
    let straight = (last - first).normalized().filter(|dir| ends.iter().all(|p| (*p - first).cross(*dir).abs() <= 1e-6 * len.max(1.0)));
    let Some(dir) = straight else {
        let lines: Vec<[[f64; 2]; 2]> = ends.as_chunks::<2>().0.iter().map(|[a, b]| [(*a).into(), (*b).into()]).collect();
        return solidcraft_kernel::planar::lines_on_circle(&lines, 1e-6).map_or(Shape::Other, |(centre, _)| Shape::Round(centre.into()));
    };
    let along = |p: &Vec2| (*p - first).dot(dir);
    let lo = ends.iter().copied().min_by(|p, q| along(p).total_cmp(&along(q))).unwrap_or(first);
    let hi = ends.iter().copied().max_by(|p, q| along(p).total_cmp(&along(q))).unwrap_or(last);
    Shape::Straight([lo, hi])
}

impl Picked {
    /// The model edge it is, or the model face it outlines, by its index among the body's: on a
    /// section view, as [`Picked::section`] says; none for a line the cut made, which is neither.
    fn index(&self) -> Option<usize> {
        match (self.section, self.of) {
            (Some(on_model), Of::Edge(_)) => on_model.edge,
            (Some(on_model), Of::Outline(_)) => on_model.face,
            (None, Of::Edge(index) | Of::Outline(index)) => Some(index),
        }
    }

    /// The edge, or the outline's face: both are named by the body, the index and the path. None
    /// for a line a section's cut made, which is no edge of the model ([`Picked::made_by_cut`]).
    pub(crate) fn edge(&self) -> Option<Value> {
        Some(json!({"body": self.body, "index": self.index()?, "path": self.path}))
    }

    /// Whether it is a line a section's cut made, where the cut meets a face of the model: no
    /// edge of the model, so a tool that takes an edge can't name it.
    pub(crate) fn made_by_cut(&self) -> bool {
        matches!(self.of, Of::Edge(_)) && self.section.is_some_and(|on_model| on_model.edge.is_none())
    }

    /// Whether it is a circle or an arc a section's cut made, such as where a cut across a shaft
    /// meets its round face: round on paper, but no edge of the model, so it has no centre a tool
    /// can name. The tools that take circles say so in words of their own.
    pub(crate) fn cut_circle(&self) -> bool {
        self.made_by_cut() && matches!(self.shape, Shape::Round(_))
    }

    pub(super) fn centre(&self) -> Option<Value> {
        Some(self.centre_of(self.index()?))
    }

    /// The centre of edge `edge` of this pick's body, placed as this pick is.
    pub(super) fn centre_of(&self, edge: usize) -> Value {
        json!({"centre": {"body": self.body, "index": edge}, "path": self.path})
    }

    /// Whether the engine finds this edge's centre: it is a circle or an arc in the model. A curve
    /// round only as the view sees it, such as where two fillets meet (#25975), has a radius the
    /// engine measures but no centre to measure from.
    pub(super) fn has_centre(&self, app: &SolveApp) -> bool {
        let Some(index) = self.index() else { return false };
        let pick = EdgePick::Index { body: self.body.clone(), index };
        app.session.doc.edge_is_round(&app.session.model, &pick, &self.path)
    }

    /// Its shape on the view's own axes, before the view's turn on the sheet: what
    /// `drawing.dimension.add` reads a dimension's direction on (#27445). [`Picked::shape`] is for
    /// painting on the sheet.
    pub(super) fn on_view(&self) -> Shape {
        match self.shape {
            Shape::Straight(ends) => Shape::Straight(ends.map(|p| self.turn.back(p))),
            Shape::Round(centre) => Shape::Round(self.turn.back(centre)),
            Shape::Other => Shape::Other,
        }
    }

    pub(crate) fn is_outline(&self) -> bool {
        matches!(self.of, Of::Outline(_))
    }

    /// Whether it is the outline of only part of a cylinder in its view, such as a fillet's
    /// quarter round: one of the cylinder's silhouettes is not on the body, so it has no diameter.
    pub(super) fn is_part_of_cylinder(&self) -> bool {
        self.outline.is_some_and(|outline| !outline.whole())
    }

    /// Whether `other` is this pick again: the same edge, or the same outline line (a cylinder's two
    /// outline lines share their face, so their strokes tell them apart).
    pub(super) fn same(&self, other: &Picked) -> bool {
        self.body == other.body && self.of == other.of && self.path == other.path && (!self.is_outline() || self.stroke == other.stroke)
    }

    /// One end of a straight edge as a corner: named by the edges of this body that meet there
    /// so a corner shared with another touching body is unambiguous (#25108), falling back to the
    /// start point if no unique edge set names an end, or to the circle's centre when the edge is
    /// a round edge seen edge-on (#25581). On a section view, a line the cut shortened or made gives
    /// its end as the view draws it, a point the engine finds as a corner of the model or, on the
    /// cut, where the cut crosses an edge: no edge of the model ends there. An edge the cut leaves
    /// whole is named as on any other view.
    pub(super) fn end(&self, app: &SolveApp) -> Option<Value> {
        if let Some([start, _]) = self.drawn_ends() {
            return Some(json!({"point": [start.x, start.y, start.z], "path": self.path}));
        }
        let pick = EdgePick::Index { body: self.body.clone(), index: self.index()? };
        if let Ok(edges) = app.session.doc.edge_corner_edges(&app.session.model, &pick, &self.path) {
            let edges: Vec<Value> = edges.into_iter().map(|index| json!({"body": self.body, "index": index})).collect();
            return Some(json!({"edges": edges, "path": self.path}));
        }
        if let Ok([start, _]) = app.session.doc.edge_line(&app.session.model, &pick, &self.path) {
            return Some(json!({"point": [start.x, start.y, start.z], "path": self.path}));
        }
        app.session.doc.edge_is_round(&app.session.model, &pick, &self.path).then(|| self.centre()).flatten()
    }

    /// A straight line's two ends as a section view draws it, in the design's frame, when the cut
    /// shortened its edge or made the line: what its length, and a distance from it, is measured
    /// from, as no edge of the model ends there. None on any other view, for an edge the cut leaves
    /// whole, which its edge names, and for a line that isn't straight.
    pub(super) fn drawn_ends(&self) -> Option<[cad_values::Vec3; 2]> {
        self.section.filter(|on_model| !on_model.whole).and_then(|on_model| on_model.ends)
    }
}

/// The line under `point`, picked: on a drawn view, an edge of a body or the outline of its curved face.
/// A click (`draw`) draws the sheet's views out of date first, so it picks what the model is now;
/// a hover reads the sheet as it shows, so moving the pointer never draws a view on the window's
/// thread.
pub(super) fn pick(app: &mut SolveApp, sheet: u64, point: Vec2, band: f64, draw: bool) -> Result<Option<(u64, Picked)>, String> {
    let line = if draw { drawing_scene::line_at } else { drawing_scene::line_shown_at };
    let Some(hit) = line(&mut app.session, sheet, point, band).map_err(|error| error.to_string())? else { return Ok(None) };
    let of = match hit.source {
        Source::Edge { edge, .. } => Of::Edge(edge),
        Source::Silhouette { face } => Of::Outline(face),
    };
    let (outline, index) = match of {
        Of::Edge(index) => (false, index),
        Of::Outline(index) => (true, index),
    };
    // A click reads a view of another configuration or pose on its copy of the design; a hover
    // makes no copy, and names nothing there.
    let section = solidcraft_engine::cmd::drawing_picked_on_section(&app.session, hit.view, hit.body.index, outline, index, draw);
    Ok(Some((
        hit.view,
        Picked {
            body: hit.body.body,
            of,
            path: hit.body.path,
            shape: shape_of(&hit.path),
            stroke: hit.path,
            turn: hit.turn,
            outline: None,
            round: None,
            ends: None,
            section,
        },
    )))
}

/// `picked` with its outline read: for an outline, the surface its face lies on ([`Picked::round`])
/// and, on a cylinder, the cylinder as `view` shows it and which of its silhouettes the picked
/// stroke is ([`Picked::outline`]), from a point in the stroke's middle; both on the model the view
/// draws. Read once at the click, since a hover need not know.
pub(super) fn with_outline(app: &SolveApp, view: u64, picked: Picked) -> Picked {
    let (Of::Outline(_), Some(face)) = (picked.of, picked.index()) else { return picked };
    let at = picked.stroke.first().map(|seg| seg.point_at(0.5));
    let read = at.and_then(|at| solidcraft_engine::cmd::drawing_picked_outline(&app.session, view, &picked.body, face, &picked.path, at));
    Picked { outline: read.and_then(|r| r.outline), round: read.map(|r| r.round), ends: read.and_then(|r| r.ends), ..picked }
}

/// Paints a picked edge's stroke, so the picks show.
pub(super) fn paint_pick(painter: &egui::Painter, at: OnScreen, shape: Shape, path: &[Seg2]) {
    let stroke = egui::Stroke::new(2.5, Tokens::get().accent);
    if let Shape::Straight([a, b]) = shape {
        painter.line_segment([at.screen(a), at.screen(b)], stroke);
        return;
    }
    for seg in path {
        let line: Vec<egui::Pos2> = (0..=24).map(|i| at.screen(seg.point_at(f64::from(i) / 24.0))).collect();
        painter.add(egui::Shape::line(line, stroke));
    }
}

/// The edge a click at `point` would pick, kept while the pointer rests there. None when the tool
/// picks nothing more (`more` false), where a click places what it picked instead.
pub(super) fn hovered(app: &mut SolveApp, at: OnScreen, sheet: u64, point: Vec2, band: f64, more: bool) -> Option<(u64, Picked)> {
    if !more {
        app.drawing_workspace.edge_hover = None;
        return None;
    }
    let revision = app.session.revision;
    let drawn = drawing_scene::drawn_serial(&app.session);
    let kept = app
        .drawing_workspace
        .edge_hover
        .take()
        // A miss is not kept: the view under the pointer may be drawn since, and picking again
        // draws nothing ([`drawing_scene::line_shown_at`]). A line is kept only while the sheet is
        // as drawn when it was picked.
        .filter(|h| {
            h.sheet == sheet && h.revision == revision && h.drawn == drawn && h.hit.is_some() && h.at.dist(point) * at_scale(at) <= RELAYOUT_PX
        });
    let hover = kept.unwrap_or_else(|| Hover { sheet, revision, drawn, at: point, hit: pick(app, sheet, point, band, false).ok().flatten() });
    let hit = hover.hit.clone();
    app.drawing_workspace.edge_hover = Some(hover);
    hit
}

/// Paper points per millimetre on screen.
pub(super) fn at_scale(at: OnScreen) -> f64 {
    at.screen(Vec2::new(1.0, 0.0)).x as f64 - at.screen(Vec2::ZERO).x as f64
}

/// What is shaded under the pointer, for tests: its shape on paper.
#[cfg(test)]
pub(crate) fn hovered_shape(app: &SolveApp) -> Option<Shape> {
    app.drawing_workspace.edge_hover.as_ref().and_then(|h| h.hit.as_ref().map(|(_, picked)| picked.shape))
}

/// Picks on a section view, shared by the drawing tools' tests.
#[cfg(test)]
pub(crate) mod section_tests {
    use solidcraft_engine::doc::ids;

    use super::*;

    /// The tube of #24290 (Ø60 × 40, a Ø30 bore, the bore's top edge chamfered 4), a top view and a
    /// full section through its axis, at 1:1: the app, the sheet, the section's id and its centre on
    /// the sheet. The section is 60 wide and 40 high about its centre.
    pub(crate) fn sectioned_tube() -> (SolveApp, u64, u64, Vec2) {
        tube_cut("top", json!({"kind": "full", "points": [[-40, 0], [40, 0]], "arrows": "left"}))
    }

    /// The same tube, its front view and a full section across its axis, halfway up, at 1:1: the
    /// section shows the ring the cut makes, Ø60 outside and Ø30 inside, about its centre.
    pub(crate) fn tube_cut_across() -> (SolveApp, u64, u64, Vec2) {
        // The front view's plane runs along the model's x and up its z.
        tube_cut("front", json!({"kind": "full", "points": [[-40, 20], [40, 20]], "arrows": "left"}))
    }

    /// The tube, its base view from `named` and the section `line` cuts on it.
    fn tube_cut(named: &str, line: Value) -> (SolveApp, u64, u64, Vec2) {
        let mut s = solidcraft_engine_app::session();
        for (command, params) in [
            ("solid.cylinder", json!({"diameter": 60, "height": 40})),
            ("solid.cylinder", json!({"diameter": 30, "height": 40, "operation": "cut"})),
            ("solid.chamfer", json!({"edges": [[-15, 0, 40]], "distance": 4})),
            ("drawing.create", json!({})),
        ] {
            s.execute(command, &params).unwrap();
        }
        let base =
            s.execute("drawing.view.base", &json!({"sheet": "Sheet 1", "view": named, "scale": "1:1", "position_mm": [80, 150]})).unwrap()["view"]
                .clone();
        let section = s.execute("drawing.view.section", &json!({"parent": base, "line": line})).unwrap()["view"].clone();
        let section = ids::decode(section.as_str().unwrap()).unwrap();
        let d = s.drawing("drawing.inspect").unwrap();
        let (sheet, centre) = (d.sheets[0].id, d.view_centre(section).unwrap());
        (SolveApp::new(s, crate::Services::default()), sheet, section, centre)
    }

    /// The line a click `at` from the section's centre picks, on paper.
    pub(crate) fn picked(app: &mut SolveApp, sheet: u64, centre: Vec2, at: Vec2) -> Picked {
        pick(app, sheet, centre + at, 0.3, true).unwrap().unwrap_or_else(|| panic!("no line at {at:?}")).1
    }

    /// A line picked on a section is named by what it is on the model, not by the cut's own
    /// numbers: the wall's outer line and the bore's, which the cut made, are no edges of the
    /// model, each on its face; the chamfer's rim, seen edge on behind the cut, is its edge.
    #[test]
    fn the_shared_pick_names_a_section_line_by_the_model() {
        let (mut app, sheet, _, centre) = sectioned_tube();
        let face_name = |app: &SolveApp, line: &Picked| {
            let index = line.section.and_then(|on_model| on_model.face).unwrap_or_else(|| panic!("no face for {line:?}"));
            let pick = EdgePick::Index { body: line.body.clone(), index };
            app.session.doc.face_reference(&app.session.model, &pick, &line.path).unwrap().name
        };
        let outer = picked(&mut app, sheet, centre, Vec2::new(30.0, 0.0));
        let bore = picked(&mut app, sheet, centre, Vec2::new(15.0, 0.0));
        for (line, face) in [(&outer, "F1:side"), (&bore, "F2:side")] {
            assert!(line.made_by_cut() && line.edge().is_none() && !line.cut_circle(), "{line:?}");
            assert_eq!(face_name(&app, line), face);
        }
        let rim = picked(&mut app, sheet, centre, Vec2::new(0.0, 20.0));
        assert!(!rim.made_by_cut() && rim.edge().is_some() && rim.has_centre(&app), "{rim:?}");
    }
}
