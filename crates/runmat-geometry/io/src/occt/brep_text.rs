//! Structural check of BREP text before the kernel reads it.
//!
//! The kernel's BREP reader trusts the counts and references in the file: a file that was cut off
//! or altered makes it follow a missing entry or wait for text that never comes. This check walks
//! the published grammar of the format (text versions 1 to 3) once, front to back, and reports the
//! first place where the text ends too early, a value is not of the expected kind, or a reference
//! points at an entry that does not exist. Some of these the kernel ignores, and loads the file
//! with a part of it missing or misplaced; they are refused as well. Whether intact geometry makes
//! sense stays the kernel's decision.
//!
//! Every step consumes text or stops, so the check ends with the file.
use std::fmt;

/// Trimmed and offset geometry nests one record inside the next. Files nest a few levels.
const MAX_NESTED_RECORDS: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BrepTextDamage {
    line: usize,
    section: &'static str,
    problem: Problem,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Problem {
    Ends,
    Unexpected {
        expected: &'static str,
        found: String,
    },
    MissingEntry {
        entry: &'static str,
        number: i64,
        count: usize,
    },
}

impl fmt::Display for BrepTextDamage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { line, section, .. } = self;
        match &self.problem {
            Problem::Ends => write!(f, "it ends inside {section} (line {line})"),
            Problem::Unexpected { expected, found } => write!(
                f,
                "line {line}, in {section}, has `{found}` where {expected}"
            ),
            Problem::MissingEntry {
                entry,
                number,
                count,
            } => write!(
                f,
                "line {line}, in {section}, refers to {entry} {number}, but the file has {count}"
            ),
        }
    }
}

/// Checks `bytes` when they carry a BREP text header. Anything else is left to the kernel, which
/// refuses text without that header on its own.
pub(crate) fn check_brep_text(bytes: &[u8]) -> Result<(), BrepTextDamage> {
    let Some((version, start)) = header(bytes) else {
        return Ok(());
    };
    let line = 1 + bytes[..start].iter().filter(|byte| **byte == b'\n').count();
    Reader {
        bytes,
        position: start,
        line,
        section: "the list of locations",
        version,
        counts: Counts::default(),
    }
    .file()
}

/// Finds the header line and returns the version with the position after that line.
fn header(bytes: &[u8]) -> Option<(u8, usize)> {
    const HEADER: &[u8] = b"CASCADE Topology V";
    let at = bytes
        .windows(HEADER.len())
        .position(|window| window == HEADER)?;
    let version = *bytes.get(at + HEADER.len())?;
    let end = bytes[at..]
        .iter()
        .position(|byte| matches!(byte, b'\n' | b'\r'))
        .map_or(bytes.len(), |length| at + length);
    (b'1'..=b'3')
        .contains(&version)
        .then_some((version - b'0', end))
}

#[derive(Default)]
struct Counts {
    locations: usize,
    curves_2d: usize,
    curves_3d: usize,
    polygons_3d: usize,
    polygons_on_triangulations: usize,
    surfaces: usize,
    triangulations: usize,
}

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
    line: usize,
    section: &'static str,
    version: u8,
    counts: Counts,
}

type Checked<T = ()> = Result<T, BrepTextDamage>;

impl<'a> Reader<'a> {
    fn file(&mut self) -> Checked {
        self.counts.locations = self.locations()?;
        self.counts.curves_2d = self.list("Curve2ds", "the list of 2D curves", |r| r.curve(2))?;
        self.counts.curves_3d = self.list("Curves", "the list of curves", |r| r.curve(3))?;
        self.counts.polygons_3d =
            self.list("Polygon3D", "the list of 3D polygons", Self::polygon_3d)?;
        self.counts.polygons_on_triangulations = self.list(
            "PolygonOnTriangulations",
            "the list of polygons on triangulations",
            Self::polygon_on_triangulation,
        )?;
        self.counts.surfaces = self.list("Surfaces", "the list of surfaces", Self::surface)?;
        self.counts.triangulations = self.list(
            "Triangulations",
            "the list of triangulations",
            Self::triangulation,
        )?;
        self.shapes()
    }

    // ---- words and values ----

    fn peek(&mut self) -> Option<&'a [u8]> {
        while let Some(byte) = self.bytes.get(self.position) {
            if !byte.is_ascii_whitespace() && *byte != 0x0b {
                break;
            }
            self.line += usize::from(*byte == b'\n');
            self.position += 1;
        }
        let rest = &self.bytes[self.position..];
        let length = rest
            .iter()
            .position(|byte| byte.is_ascii_whitespace() || *byte == 0x0b)
            .unwrap_or(rest.len());
        (length > 0).then(|| &rest[..length])
    }

    fn word(&mut self) -> Checked<&'a [u8]> {
        let word = self.peek().ok_or_else(|| self.damage(Problem::Ends))?;
        self.position += word.len();
        Ok(word)
    }

    fn damage(&self, problem: Problem) -> BrepTextDamage {
        BrepTextDamage {
            line: self.line,
            section: self.section,
            problem,
        }
    }

    fn unexpected(&self, expected: &'static str, found: &[u8]) -> BrepTextDamage {
        // The last word of a file that was cut off is often a piece of a value.
        if self.position == self.bytes.len() {
            return self.damage(Problem::Ends);
        }
        let mut found: String = String::from_utf8_lossy(found)
            .chars()
            .filter(|character| !character.is_control())
            .collect();
        if found.chars().count() > 40 {
            found = found.chars().take(40).chain("...".chars()).collect();
        }
        self.damage(Problem::Unexpected { expected, found })
    }

    fn literal(&mut self, literal: &'static str) -> Checked {
        let word = self.word()?;
        if word == literal.as_bytes() {
            return Ok(());
        }
        let expected = match literal {
            "p" => "the letter `p` belongs",
            _ => "the heading of this list belongs",
        };
        Err(self.unexpected(expected, word))
    }

    fn integer(&mut self) -> Checked<i64> {
        let word = self.word()?;
        parse::<i32>(word)
            .map(i64::from)
            .ok_or_else(|| self.unexpected("a whole number belongs", word))
    }

    fn count(&mut self) -> Checked<usize> {
        let word = self.word()?;
        parse::<i32>(word)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| self.unexpected("a count belongs", word))
    }

    fn flag(&mut self) -> Checked<bool> {
        match self.word()? {
            b"0" => Ok(false),
            b"1" => Ok(true),
            word => Err(self.unexpected("0 or 1 belongs", word)),
        }
    }

    fn real(&mut self) -> Checked<f64> {
        let word = self.word()?;
        parse::<f64>(word)
            .filter(|value| value.is_finite())
            .ok_or_else(|| self.unexpected("a number belongs", word))
    }

    fn reals(&mut self, count: usize) -> Checked {
        for _ in 0..count {
            self.real()?;
        }
        Ok(())
    }

    /// The part of its curve that an edge covers, from the lower to the upper parameter.
    fn range(&mut self) -> Checked {
        let start = self.real()?;
        let word = self.peek().unwrap_or_default();
        if self.real()? < start {
            return Err(self.unexpected("the upper end of the edge's range belongs", word));
        }
        Ok(())
    }

    /// A reference to entry `1..=count`, or 0 for none where the format allows it.
    fn reference(&mut self, entry: &'static str, first: i64, count: usize) -> Checked<i64> {
        let number = self.integer()?;
        if number < first || number > count as i64 {
            return Err(self.damage(Problem::MissingEntry {
                entry,
                number,
                count,
            }));
        }
        Ok(number)
    }

    fn list(
        &mut self,
        heading: &'static str,
        section: &'static str,
        mut entry: impl FnMut(&mut Self) -> Checked,
    ) -> Checked<usize> {
        self.section = section;
        self.literal(heading)?;
        let count = self.count()?;
        for _ in 0..count {
            entry(self)?;
        }
        Ok(count)
    }

    // ---- locations ----

    fn locations(&mut self) -> Checked<usize> {
        let mut read = 0;
        self.list("Locations", "the list of locations", |r| {
            match r.word()? {
                b"1" => r.reals(12)?,
                b"2" => {
                    while r.reference("location", 0, read)? != 0 {
                        r.integer()?;
                    }
                }
                word => return Err(r.unexpected("a location type belongs", word)),
            }
            read += 1;
            Ok(())
        })
    }

    // ---- geometry ----

    /// Curves in the plane and in space share their records; space curves add a plane normal.
    fn curve(&mut self, dimension: usize) -> Checked {
        let normal = if dimension == 3 { 3 } else { 0 };
        for _ in 0..MAX_NESTED_RECORDS {
            match self.word()? {
                b"1" => return self.reals(2 * dimension),
                b"2" => return self.reals(3 * dimension + normal + 1),
                b"3" | b"5" => return self.reals(3 * dimension + normal + 2),
                b"4" => return self.reals(3 * dimension + normal + 1),
                b"6" => {
                    let rational = self.flag()?;
                    let poles = self.count()? + 1;
                    return self.poles(poles, dimension, rational);
                }
                b"7" => {
                    let rational = self.flag()?;
                    self.flag()?;
                    self.count()?;
                    let poles = self.count()?;
                    let knots = self.count()?;
                    self.poles(poles, dimension, rational)?;
                    return self.knots(knots);
                }
                // The trimmed and the offset curve are followed by the curve they are made from.
                b"8" => self.reals(2)?,
                b"9" => self.reals(1 + normal)?,
                word => return Err(self.unexpected("a curve type belongs", word)),
            }
        }
        Err(self.unexpected("a curve that is not made from another one belongs", b"8"))
    }

    fn surface(&mut self) -> Checked {
        const PLACEMENT: usize = 12;
        for _ in 0..MAX_NESTED_RECORDS {
            match self.word()? {
                b"1" => return self.reals(PLACEMENT),
                b"2" | b"4" => return self.reals(PLACEMENT + 1),
                b"3" | b"5" => return self.reals(PLACEMENT + 2),
                b"6" => {
                    self.reals(3)?;
                    return self.curve(3);
                }
                b"7" => {
                    self.reals(6)?;
                    return self.curve(3);
                }
                b"8" => {
                    let rational = self.flag()? | self.flag()?;
                    let poles = (self.count()? + 1).saturating_mul(self.count()? + 1);
                    return self.poles(poles, 3, rational);
                }
                b"9" => {
                    let rational = self.flag()? | self.flag()?;
                    self.flag()?;
                    self.flag()?;
                    self.count()?;
                    self.count()?;
                    let poles = self.count()?.saturating_mul(self.count()?);
                    let (u_knots, v_knots) = (self.count()?, self.count()?);
                    self.poles(poles, 3, rational)?;
                    self.knots(u_knots)?;
                    return self.knots(v_knots);
                }
                // The trimmed and the offset surface are followed by the one they are made from.
                b"10" => self.reals(4)?,
                b"11" => self.reals(1)?,
                word => return Err(self.unexpected("a surface type belongs", word)),
            }
        }
        Err(self.unexpected("a surface that is not made from another one belongs", b"10"))
    }

    fn poles(&mut self, count: usize, dimension: usize, rational: bool) -> Checked {
        for _ in 0..count {
            self.reals(dimension + usize::from(rational))?;
        }
        Ok(())
    }

    fn knots(&mut self, count: usize) -> Checked {
        for _ in 0..count {
            self.reals(1)?;
            self.count()?;
        }
        Ok(())
    }

    // ---- polygons and triangulations ----

    fn polygon_3d(&mut self) -> Checked {
        let nodes = self.count()?;
        let parameters = self.flag()?;
        self.reals(1)?;
        self.poles(nodes, 3, false)?;
        self.reals(if parameters { nodes } else { 0 })
    }

    fn polygon_on_triangulation(&mut self) -> Checked {
        let nodes = self.count()?;
        for _ in 0..nodes {
            self.count()?;
        }
        self.literal("p")?;
        self.reals(1)?;
        let parameters = self.flag()?;
        self.reals(if parameters { nodes } else { 0 })
    }

    fn triangulation(&mut self) -> Checked {
        let nodes = self.count()?;
        let triangles = self.count()?;
        let parameters = self.flag()?;
        let normals = self.version >= 3 && self.flag()?;
        self.reals(1)?;
        self.poles(nodes, 3, false)?;
        self.poles(if parameters { nodes } else { 0 }, 2, false)?;
        for _ in 0..triangles {
            for _ in 0..3 {
                self.reference("node", 1, nodes)?;
            }
        }
        self.poles(if normals { nodes } else { 0 }, 3, false)
    }

    // ---- shapes ----

    fn shapes(&mut self) -> Checked {
        self.section = "the list of shapes";
        self.literal("TShapes")?;
        let count = self.count()?;
        for read in 0..count {
            match self.word()? {
                b"Ve" => self.vertex()?,
                b"Ed" => self.edge()?,
                b"Fa" => self.face()?,
                b"Wi" | b"Sh" | b"So" | b"CS" | b"Co" => {}
                word => return Err(self.unexpected("a shape type belongs", word)),
            }
            let flags = self.word()?;
            if flags.len() != 7 || !flags.iter().all(|flag| matches!(flag, b'0' | b'1')) {
                return Err(self.unexpected("the seven shape flags belong", flags));
            }
            loop {
                let word = self.word()?;
                if word == b"*" {
                    break;
                }
                self.use_of_shape(word, count - read, count)?;
            }
        }
        // The last line names the shape that the file describes. A file without shapes has none.
        if count > 0 {
            let word = self.word()?;
            self.use_of_shape(word, 0, count)?;
        }
        Ok(())
    }

    /// `+12 0`: orientation, shape number and location. Shapes are numbered from the end of the
    /// list, so a shape is made from shapes with numbers above `own`.
    fn use_of_shape(&mut self, word: &[u8], own: usize, count: usize) -> Checked {
        let number = match word {
            [b'+' | b'-' | b'i' | b'e', number @ ..] => parse::<i32>(number),
            _ => None,
        }
        .ok_or_else(|| self.unexpected("a shape reference belongs", word))?;
        if i64::from(number) <= own as i64 || i64::from(number) > count as i64 {
            return Err(self.damage(Problem::MissingEntry {
                entry: "shape",
                number: number.into(),
                count,
            }));
        }
        self.location()
    }

    fn location(&mut self) -> Checked {
        self.reference("location", 0, self.counts.locations)?;
        Ok(())
    }

    fn vertex(&mut self) -> Checked {
        self.reals(1 + 3)?;
        loop {
            self.reals(1)?;
            match self.word()? {
                b"0" => return Ok(()),
                b"1" => {
                    self.reference("curve", 0, self.counts.curves_3d)?;
                }
                b"2" => {
                    self.reference("2D curve", 0, self.counts.curves_2d)?;
                    self.reference("surface", 0, self.counts.surfaces)?;
                }
                b"3" => {
                    self.reals(1)?;
                    self.reference("surface", 0, self.counts.surfaces)?;
                }
                word => return Err(self.unexpected("a kind of vertex position belongs", word)),
            }
            self.location()?;
        }
    }

    fn edge(&mut self) -> Checked {
        self.reals(1)?;
        for _ in 0..3 {
            self.flag()?;
        }
        loop {
            match self.word()? {
                b"0" => return Ok(()),
                b"1" => {
                    self.reference("curve", 0, self.counts.curves_3d)?;
                    self.location()?;
                    self.range()?;
                }
                kind @ (b"2" | b"3") => {
                    self.reference("2D curve", 0, self.counts.curves_2d)?;
                    if kind == b"3" {
                        self.second_curve_and_continuity()?;
                    }
                    self.reference("surface", 0, self.counts.surfaces)?;
                    self.location()?;
                    self.range()?;
                    // Version 2 repeats the end points of the curve on the surface.
                    self.reals(if self.version == 2 { 4 } else { 0 })?;
                }
                b"4" => {
                    let word = self.word()?;
                    self.continuity(word)?;
                    for _ in 0..2 {
                        self.reference("surface", 0, self.counts.surfaces)?;
                        self.location()?;
                    }
                }
                b"5" => {
                    self.reference("3D polygon", 0, self.counts.polygons_3d)?;
                    self.location()?;
                }
                kind @ (b"6" | b"7") => {
                    for _ in 0..if kind == b"7" { 2 } else { 1 } {
                        self.reference(
                            "polygon on triangulation",
                            0,
                            self.counts.polygons_on_triangulations,
                        )?;
                    }
                    self.reference("triangulation", 0, self.counts.triangulations)?;
                    self.location()?;
                }
                word => return Err(self.unexpected("a kind of edge curve belongs", word)),
            }
        }
    }

    /// Writers leave out the space between the second curve and the continuity: `3  3 4CN 1 0`.
    fn second_curve_and_continuity(&mut self) -> Checked {
        let word = self.word()?;
        let digits = word.iter().take_while(|byte| byte.is_ascii_digit()).count();
        let (number, continuity) = word.split_at(digits);
        let number = parse::<i32>(number)
            .map(i64::from)
            .ok_or_else(|| self.unexpected("a 2D curve number belongs", word))?;
        if number > self.counts.curves_2d as i64 {
            return Err(self.damage(Problem::MissingEntry {
                entry: "2D curve",
                number,
                count: self.counts.curves_2d,
            }));
        }
        if continuity.is_empty() {
            let word = self.word()?;
            self.continuity(word)
        } else {
            self.continuity(continuity)
        }
    }

    fn continuity(&self, word: &[u8]) -> Checked {
        match word {
            b"C0" | b"C1" | b"C2" | b"C3" | b"CN" | b"G1" | b"G2" => Ok(()),
            _ => Err(self.unexpected("a continuity such as `C1` belongs", word)),
        }
    }

    fn face(&mut self) -> Checked {
        self.flag()?;
        self.reals(1)?;
        self.reference("surface", 0, self.counts.surfaces)?;
        self.location()?;
        // Line breaks matter here and nowhere else: the kernel drops the rest of this line and
        // takes the whole next one as the optional `2 <triangulation>`. A missing or an added
        // blank line therefore shifts everything after it.
        self.skip_line();
        if self.line_starts_with(b'2') {
            self.word()?;
            self.reference("triangulation", 0, self.counts.triangulations)?;
        } else {
            self.skip_line();
        }
        Ok(())
    }

    fn skip_line(&mut self) {
        let rest = &self.bytes[self.position..];
        match rest.iter().position(|byte| *byte == b'\n') {
            Some(length) => {
                self.position += length + 1;
                self.line += 1;
            }
            None => self.position = self.bytes.len(),
        }
    }

    fn line_starts_with(&self, first: u8) -> bool {
        self.bytes[self.position..]
            .iter()
            .find(|byte| !matches!(byte, b' ' | b'\t'))
            == Some(&first)
    }
}

fn parse<T: std::str::FromStr>(word: &[u8]) -> Option<T> {
    std::str::from_utf8(word).ok()?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::check_brep_text;

    /// Shapes the importer refuses for other reasons still have intact text.
    #[test]
    fn intact_text_with_nested_records_passes() {
        for bytes in [
            &include_bytes!("../../tests/fixtures/brep-text/revolved-v3.brep")[..],
            include_bytes!("../../tests/fixtures/brep-text/placed-compound-v2.brep"),
            include_bytes!("../../tests/fixtures/meshing_torus.brep"),
        ] {
            assert_eq!(check_brep_text(bytes), Ok(()));
        }
    }

    #[test]
    fn text_without_a_known_header_is_left_to_the_kernel() {
        for bytes in [
            &b""[..],
            b"no geometry",
            b"Open CASCADE Topology V4, (c) Open Cascade\n\x00\x01",
        ] {
            assert_eq!(check_brep_text(bytes), Ok(()));
        }
    }

    #[test]
    fn every_cut_ends_the_check() {
        let bytes = include_bytes!("../../tests/fixtures/brep-text/cut-mesh-normals-v3.brep");
        let header = 40;
        for cut in header..bytes.trim_ascii_end().len() - 4 {
            assert!(check_brep_text(&bytes[..cut]).is_err(), "cut after {cut}");
        }
    }

    #[test]
    fn records_nested_without_end_are_refused() {
        let nested = "8 0 1\n".repeat(100_000);
        let text = format!(
            "CASCADE Topology V3, (c) Open Cascade\nLocations 0\nCurve2ds 0\nCurves 1\n{nested}"
        );
        assert!(check_brep_text(text.as_bytes()).is_err());
    }
}
