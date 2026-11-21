//! Resolve all worker partitions from the selected immutable footer. The
//! caller keeps the logical table projection and applies RowFilter after
//! the worker returns the original nullable Arrow values.
use super::*;
use crate::execution::native_parquet::{ParquetPartitionPlan, SchemaRef};
use ::parquet::arrow::parquet_to_arrow_schema_by_columns;
use runmat_builtins::ParquetPartitionMethod;

pub(in crate::builtins::table) struct ParquetParallelFile {
    metadata: Arc<ParquetMetaData>,
    projection: projection::TableProjection,
    options: ParquetReadOptions,
    schema: SchemaRef,
    root_columns: Vec<u64>,
}

impl ParquetParallelFile {
    pub(in crate::builtins::table) async fn prepare(
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        file: &SelectedPinnedFile<'_>,
        controls: &DatastoreProjectionOptions,
        binding: &mut Option<ParquetDatastoreBinding>,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<Self> {
        require_ordinary(runtime, allocation)?;
        let metadata = Arc::new(footer(runtime, allocation, file, check).await?);
        let decoder =
            ParquetPushDecoderBuilder::try_new_decoder(Arc::clone(&metadata)).map_err(decode)?;
        let (projection, options) = match binding {
            Some(binding) => binding.projection(decoder.schema(), decoder.parquet_schema())?,
            None => {
                let first = ParquetDatastoreBinding::prepare(
                    decoder.schema(),
                    decoder.parquet_schema(),
                    controls,
                )?;
                let projected = first.projection(decoder.schema(), decoder.parquet_schema())?;
                *binding = Some(first);
                projected
            }
        };
        let physical = decoder.parquet_schema();
        let mask = projection.mask();
        let mut root_columns = Vec::new();
        for leaf in 0..physical.num_columns() {
            check()?;
            if mask.leaf_included(leaf) {
                let root = physical.get_column_root_idx(leaf) as u64;
                if root_columns.last() != Some(&root) {
                    root_columns.push(root);
                }
            }
        }
        let projected_schema = parquet_to_arrow_schema_by_columns(
            physical,
            mask,
            metadata.file_metadata().key_value_metadata(),
        )
        .map_err(decode)?;
        // ParquetRecordBatchReader retains projected Fields, without the
        // file-level schema metadata. Table projection owns the original.
        let schema = Arc::new(arrow_schema::Schema::new(projected_schema.fields().clone()));
        check()?;
        Ok(Self {
            metadata,
            projection,
            options,
            schema,
            root_columns,
        })
    }

    pub(in crate::builtins::table) fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    pub(in crate::builtins::table) fn next_plan(
        &self,
        next_group: &mut usize,
        method: ParquetPartitionMethod,
        block_bytes: u64,
        batch_rows: u32,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<Option<ParquetPartitionPlan>> {
        let groups = self.metadata.row_groups();
        if groups.is_empty() && *next_group == 0 {
            *next_group = 1;
            return Ok(Some(ParquetPartitionPlan {
                row_groups: None,
                root_columns: Some(self.root_columns.clone()),
                rows: 0,
                batch_rows,
            }));
        }
        if *next_group >= groups.len() {
            return Ok(None);
        }
        let start = *next_group;
        let end = match method {
            ParquetPartitionMethod::File => groups.len(),
            ParquetPartitionMethod::RowGroup | ParquetPartitionMethod::Auto => start + 1,
            ParquetPartitionMethod::Bytes => {
                let mut bytes = 0_u64;
                let mut end = start;
                while end < groups.len() {
                    check()?;
                    let group_bytes =
                        u64::try_from(groups[end].compressed_size()).map_err(decode)?;
                    let next = bytes
                        .checked_add(group_bytes)
                        .ok_or_else(|| decode("Parquet partition extent overflow"))?;
                    if end != start && next > block_bytes {
                        break;
                    }
                    end += 1;
                    bytes = next;
                }
                end
            }
        };
        let rows = groups[start..end].iter().try_fold(0_u64, |total, group| {
            check()?;
            u64::try_from(group.num_rows())
                .ok()
                .and_then(|rows| total.checked_add(rows))
                .ok_or_else(|| decode("Parquet partition row count overflow"))
        })?;
        *next_group = end;
        Ok(Some(ParquetPartitionPlan {
            row_groups: (method != ParquetPartitionMethod::File)
                .then_some(start as u64..end as u64),
            root_columns: Some(self.root_columns.clone()),
            rows,
            batch_rows,
        }))
    }

    pub(in crate::builtins::table) async fn convert(
        &self,
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        batch: Option<&RecordBatch>,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<RootedValue> {
        project_batch(
            runtime,
            allocation,
            &self.projection,
            &self.options,
            batch,
            None,
            check,
        )
        .await
    }
}
