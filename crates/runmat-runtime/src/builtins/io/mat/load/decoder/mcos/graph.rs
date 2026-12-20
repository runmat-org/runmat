//! Decode graph data as primitive endpoints and two property tables.
//! Only the fixed graph and table references are
//! followed. An ordinary uint32 column must never become an object.
use super::*;

fn reference_ids(a: &MatArray) -> BuiltinResult<(u32, u32)> {
    if let MatData::Numeric {
        real: NumericStorage::U32(v),
        imag: None,
    } = &a.data
    {
        if let [0xdd000000, 2, 1, 1, id, class] = v.as_slice() {
            require(a.dims == [6, 1])?;
            return Ok((*id, *class));
        }
    }
    Err(invalid())
}

fn column(a: MatArray) -> BuiltinResult<Vec<u64>> {
    if let MatData::Numeric {
        real: NumericStorage::U64(v),
        imag: None,
    } = a.data
    {
        require(a.dims == [v.len(), 1])?;
        return Ok(v);
    }
    Err(invalid())
}

fn endpoints(ir: &[u64], jc: &[u64], directed: bool, multi: bool) -> BuiltinResult<Vec<f64>> {
    require(jc.first() == Some(&0) && jc.last() == Some(&(ir.len() as u64)))?;
    let n = jc.len() - 1;
    let mut starts = Vec::new();
    let mut ends = Vec::new();
    for (i, w) in jc.windows(2).enumerate() {
        let rows = ir
            .get(
                usize::try_from(w[0]).map_err(|_| invalid())?
                    ..usize::try_from(w[1]).map_err(|_| invalid())?,
            )
            .ok_or_else(invalid)?;
        require(rows.is_sorted() && rows.last().is_none_or(|&j| j < n as u64))?;
        let mut k = 0;
        while k < rows.len() {
            let j = rows[k] as usize;
            let copies = rows[k..].partition_point(|&r| r == j as u64);
            k += copies;
            let count = if directed {
                copies
            } else if i == j {
                // An undirected loop contributes two incidences.
                require(copies % 2 == 0)?;
                copies / 2
            } else {
                let back = ir
                    .get(
                        usize::try_from(jc[j]).map_err(|_| invalid())?
                            ..usize::try_from(jc[j + 1]).map_err(|_| invalid())?,
                    )
                    .ok_or_else(invalid)?;
                let lo = back.partition_point(|&r| r < i as u64);
                require(back.partition_point(|&r| r <= i as u64).checked_sub(lo) == Some(copies))?;
                if i > j {
                    continue;
                }
                copies
            };
            require(multi || count == 1)?;
            starts.extend(std::iter::repeat_n((i + 1) as f64, count));
            ends.extend(std::iter::repeat_n((j + 1) as f64, count));
        }
    }
    starts.extend(ends);
    Ok(starts)
}

fn scalar(a: &MatArray) -> BuiltinResult<f64> {
    if let MatData::Numeric {
        real: NumericStorage::F64(v),
        imag: None,
    } = &a.data
    {
        if a.dims == [1, 1] && v.len() == 1 {
            return Ok(v[0]);
        }
    }
    Err(invalid())
}

pub(super) fn decode(
    dir: &Directory<'_>,
    seen: &mut Seen,
    name: &'static str,
    object: u32,
    class: u32,
) -> BuiltinResult<MatData> {
    let directed = name == "digraph";
    let keys = [
        "Underlying",
        "EdgeProperties",
        "NodeProperties",
        "CompatibilityHelper",
    ];
    let mut fields = properties(dir.metadata, dir.e, object, class, name, &keys, true)?
        .into_iter()
        .map(|i| dir.field(seen, i, false))
        .collect::<BuiltinResult<Vec<_>>>()?;
    let helper = fields.pop().ok_or_else(invalid)?;
    let MatData::Struct {
        field_names,
        mut field_values,
    } = helper.data
    else {
        return Err(invalid());
    };
    require(helper.dims == [1, 1] && field_names.len() == field_values.len())?;
    let len = field_names.len();
    require(
        matches!(len, 2 | 4)
            && field_names[len - 2..] == ["versionSavedFrom", "minCompatibleVersion"],
    )?;
    require(scalar(&field_values[len - 2])? == 2. && scalar(&field_values[len - 1])? == 2.)?;
    // Multigraph files carry a simplified view for older readers. The
    // SaveMultigraph record owns the complete adjacency and property rows.
    if len == 4 {
        require(field_names[..2] == ["WarnIfLoadingPreR2018a", "SaveMultigraph"])?;
        let saved = field_values.swap_remove(1);
        let MatData::Struct {
            field_names,
            field_values,
        } = saved.data
        else {
            return Err(invalid());
        };
        require(saved.dims == [1, 1] && field_names == keys[..3])?;
        fields = field_values;
    }
    let [underlying, edges, nodes]: [MatArray; 3] = fields.try_into().map_err(|_| invalid())?;
    let (id, cid) = reference_ids(&underlying)?;
    let backing = if directed { "MLDigraph" } else { "MLGraph" };
    let [ir, jc, multi]: [usize; 3] = properties(
        dir.metadata,
        dir.e,
        id,
        cid,
        backing,
        &["Ir", "Jc", "IsMultigraph"],
        true,
    )?
    .try_into()
    .map_err(|_| invalid())?;
    let ir = column(dir.field(seen, ir, false)?)?;
    let jc = column(dir.field(seen, jc, false)?)?;
    let pairs = endpoints(&ir, &jc, directed, multi == 1)?;
    let count = pairs.len() / 2;
    let mut output = vec![MatArray {
        class: MatClass::Double,
        dims: vec![count, 2],
        data: MatData::Numeric {
            real: NumericStorage::F64(pairs),
            imag: None,
        },
    }];
    for (table, height) in [(edges, count), (nodes, jc.len() - 1)] {
        let (id, cid) = reference_ids(&table)?;
        let fields = dir.fields(seen, "table", id, cid)?;
        require(scalar(&fields[2])? == height as f64)?;
        output.push(MatArray {
            class: MatClass::Object,
            dims: vec![1, 1],
            data: MatData::McosProperties {
                name: "table",
                fields,
            },
        });
    }
    Ok(MatData::McosProperties {
        name,
        fields: output,
    })
}

#[test]
fn compressed_graph_preserves_loops_parallel_edges_and_direction() {
    let rows = [0, 0, 1, 1, 0, 0];
    let ptr = [0, 4, 6];
    assert_eq!(
        endpoints(&rows, &ptr, false, true).unwrap(),
        [1., 1., 1., 1., 2., 2.]
    );
    assert!(endpoints(&rows, &ptr, false, false).is_err());
    assert!(endpoints(&[1], &[0, 1, 1], false, false).is_err());
    assert_eq!(endpoints(&[1], &[0, 1, 1], true, false).unwrap(), [1., 2.]);
    assert!(endpoints(&[2], &[0, 1, 1], true, false).is_err());
    assert!(endpoints(&[0], &[0, 1], false, true).is_err());
    assert!(endpoints(&[0], &[0, 2, 1], true, false).is_err());
}
