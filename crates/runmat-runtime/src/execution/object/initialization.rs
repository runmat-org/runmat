//! Fixed value declarations and native owners installed before publication.
//! Native states with their own physical storage use admitted factories.
#[cfg(feature = "plot-core")]
use runmat_value::GraphicsReceiverRef;
use runmat_value::{ExactObjectBuilder, ForeignRef, ObjectInstance};

pub(crate) enum ObjectNativeInitialization<'a> {
    BootstrappedValueClass(runmat_value::BootstrappedValueClass),
    ForeignHostControl(ForeignRef),
    DatasetAuthority(ForeignRef),
    MatfileAuthority(ForeignRef),
    TcpAuthority(ForeignRef),
    #[cfg(feature = "plot-core")]
    GraphicsReceiver(GraphicsReceiverRef),
    #[cfg(any(test, feature = "portfolio-qualification"))]
    AuthoredPortfolio(Option<&'a runmat_value::PortfolioCovarianceCertificate>),
    NumericFactor(&'a runmat_value::NumericFactorData),
    AnalyzerReport(runmat_value::AnalyzerReportEvidence),
    ParquetDatastoreCursor(runmat_value::ParquetDatastoreCursor),
}
impl ObjectNativeInitialization<'_> {
    pub(super) fn additional_quote(
        &self,
    ) -> Result<(usize, usize), runmat_value::ExactHostNumericAllocationError> {
        Ok(match self {
            Self::NumericFactor(_) => (
                ExactObjectBuilder::numeric_factor_native_requested_bytes(),
                ExactObjectBuilder::numeric_factor_native_retained_claim_count(),
            ),
            Self::AnalyzerReport(report) => (
                ExactObjectBuilder::analyzer_report_native_requested_bytes(report)?,
                1,
            ),
            Self::ParquetDatastoreCursor(_) => (
                ExactObjectBuilder::parquet_datastore_cursor_requested_bytes(),
                1,
            ),
            #[cfg(any(test, feature = "portfolio-qualification"))]
            Self::AuthoredPortfolio(certificate) => certificate.map_or(
                (0, 0),
                runmat_value::PortfolioCovarianceCertificate::unclaimed_quote,
            ),
            _ => (0, 0),
        })
    }
    pub(super) fn install_exact(
        self,
        builder: &mut ExactObjectBuilder,
        permit: &dyn runmat_value::ExactHostAllocationPermit,
    ) -> Result<bool, runmat_value::ExactHostNumericAllocationError> {
        Ok(match self {
            Self::BootstrappedValueClass(class) => builder.try_set_bootstrapped_value_class(class),
            Self::ForeignHostControl(value) => builder.try_set_foreign_host_control(value),
            Self::DatasetAuthority(value) => builder.try_set_dataset_authority(value),
            Self::MatfileAuthority(value) => builder.try_set_matfile_authority(value),
            Self::TcpAuthority(value) => builder.try_set_tcp_authority(value),
            #[cfg(feature = "plot-core")]
            Self::GraphicsReceiver(value) => builder.try_set_graphics_receiver(value),
            #[cfg(any(test, feature = "portfolio-qualification"))]
            Self::AuthoredPortfolio(Some(certificate)) => {
                return builder.try_set_certified_portfolio(certificate, permit)
            }
            #[cfg(any(test, feature = "portfolio-qualification"))]
            Self::AuthoredPortfolio(None) => builder.try_set_authored_portfolio(),
            Self::NumericFactor(value) => {
                return builder.try_set_numeric_factor_data(value.clone(), permit)
            }
            Self::AnalyzerReport(report) => {
                return builder.try_set_analyzer_report_evidence(report, permit)
            }
            Self::ParquetDatastoreCursor(cursor) => {
                return builder.try_set_parquet_datastore_cursor(cursor, permit)
            }
        })
    }
    pub(super) fn install_ordinary(self, object: ObjectInstance) -> ObjectInstance {
        match self {
            Self::BootstrappedValueClass(class) => object.with_bootstrapped_value_class(class),
            Self::ForeignHostControl(value) => object.with_foreign_host_control(value),
            Self::DatasetAuthority(value) => object.with_dataset_authority(value),
            Self::MatfileAuthority(value) => object.with_matfile_authority(value),
            Self::TcpAuthority(value) => object.with_tcp_authority(value),
            #[cfg(feature = "plot-core")]
            Self::GraphicsReceiver(value) => object.with_graphics_receiver(value),
            #[cfg(any(test, feature = "portfolio-qualification"))]
            Self::AuthoredPortfolio(certificate) => {
                object.with_portfolio_covariance_certificate(certificate)
            }
            Self::NumericFactor(value) => object.with_numeric_factor_data(value.clone()),
            Self::AnalyzerReport(report) => object.with_analyzer_report_evidence(report),
            Self::ParquetDatastoreCursor(cursor) => object.with_parquet_datastore_cursor(cursor),
        }
    }
}
