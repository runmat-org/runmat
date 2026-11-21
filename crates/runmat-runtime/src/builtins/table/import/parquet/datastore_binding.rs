//! The first pinned file determines the physical variables of the whole
//! datastore. Bind authored logical names to physical ordinals once.
use super::{
    datastore::{DatastoreProjectionOptions, DatastoreRowTimes},
    projection::TableProjection,
    timetable, *,
};
use ::parquet::schema::types::SchemaDescriptor;
use arrow_schema::SchemaRef;
use runmat_builtins::ParquetOutputType;

pub(in crate::builtins::table) struct ParquetDatastoreBinding {
    schema: SchemaRef,
    physical: SchemaDescriptor,
    projection: TableProjection,
    options: ParquetReadOptions,
}

impl ParquetDatastoreBinding {
    fn ordinal(names: &[String], name: &str) -> BuiltinResult<usize> {
        names
            .iter()
            .position(|candidate| candidate == name)
            .ok_or_else(|| invalid_argument(format!("parquetDatastore: unknown variable '{name}'")))
    }

    pub(super) fn selected_variable_names(
        schema: &SchemaRef,
        controls: &DatastoreProjectionOptions,
    ) -> BuiltinResult<Vec<String>> {
        let names = Self::variable_names(schema, controls)?;
        if let Some(selected) = &controls.selected {
            selected
                .iter()
                .map(|name| Self::ordinal(&names, name).map(|i| names[i].clone()))
                .collect()
        } else {
            Ok(names)
        }
    }

    pub(super) fn variable_names(
        schema: &SchemaRef,
        controls: &DatastoreProjectionOptions,
    ) -> BuiltinResult<Vec<String>> {
        let physical_names: Vec<_> = schema
            .fields()
            .iter()
            .map(|field| field.name().clone())
            .collect();
        // Check physical names even when a separate authored list replaces them.
        let default_names = naming::project(
            physical_names.iter().map(String::as_str),
            &physical_names,
            if controls.variable_names.is_some() {
                runmat_builtins::ParquetVariableNamingRule::Modify
            } else {
                controls.naming.unwrap_or_default()
            },
        )?;
        if let Some(authored) = &controls.variable_names {
            if authored.len() != physical_names.len() {
                return Err(invalid_argument(
                    "parquetDatastore: VariableNames must name every source variable",
                ));
            }
            naming::project(
                authored.iter().map(String::as_str),
                authored,
                controls.naming.unwrap_or_default(),
            )
        } else {
            Ok(default_names)
        }
    }

    pub(super) fn prepare(
        schema: &SchemaRef,
        physical: &SchemaDescriptor,
        controls: &DatastoreProjectionOptions,
    ) -> BuiltinResult<Self> {
        let names = Self::variable_names(schema, controls)?;
        let ordinal = |name: &str| Self::ordinal(&names, name);
        let mut indices = if let Some(selected) = &controls.selected {
            selected
                .iter()
                .map(|name| ordinal(name))
                .collect::<BuiltinResult<Vec<_>>>()?
        } else {
            (0..names.len()).collect()
        };
        let axis = if controls.output_class() == TIMETABLE_CLASS {
            let index = match controls.row_times.as_ref() {
                Some(DatastoreRowTimes::Name(name)) => ordinal(name)?,
                Some(DatastoreRowTimes::Index(index)) => *index,
                None => schema
                    .fields()
                    .iter()
                    .position(|field| timetable::is_time_field(field.data_type()))
                    .ok_or_else(|| {
                        invalid_argument(
                            "parquetDatastore: timetable requires a datetime or duration column",
                        )
                    })?,
            };
            if !schema
                .fields()
                .get(index)
                .is_some_and(|field| timetable::is_time_field(field.data_type()))
            {
                return Err(invalid_argument(
                    "parquetDatastore: RowTimes must select a datetime or duration column",
                ));
            }
            if !indices.contains(&index) {
                indices.push(index);
            }
            Some(names[index].clone())
        } else {
            None
        };
        if indices.iter().any(|&index| {
            matches!(
                schema.field(index).data_type(),
                arrow_schema::DataType::List(_)
                    | arrow_schema::DataType::LargeList(_)
                    | arrow_schema::DataType::Struct(_)
            )
        }) {
            return Err(invalid_variable(
                "parquetDatastore: selected nested LIST and STRUCT columns require a shared nested row owner; use parquetread for supported nested columns",
            ));
        }
        let selected_names = indices.iter().map(|&index| names[index].clone()).collect();
        let projection = TableProjection::bound(
            schema,
            physical,
            indices,
            selected_names,
            axis,
            controls.row_filter.as_ref(),
            ordinal,
        )?;
        let options = ParquetReadOptions {
            output_type: if controls.output_class() == TIMETABLE_CLASS {
                ParquetOutputType::Timetable
            } else {
                ParquetOutputType::Table
            },
            ..ParquetReadOptions::default()
        };
        Ok(Self {
            schema: schema.clone(),
            physical: physical.clone(),
            projection,
            options,
        })
    }

    pub(super) fn projection(
        &self,
        schema: &SchemaRef,
        physical: &SchemaDescriptor,
    ) -> BuiltinResult<(TableProjection, ParquetReadOptions)> {
        if schema.fields() != self.schema.fields() || physical != &self.physical {
            return Err(invalid_argument(
                "parquetDatastore: file schema differs from the first pinned input",
            ));
        }
        Ok((self.projection.clone(), self.options.clone()))
    }
}
