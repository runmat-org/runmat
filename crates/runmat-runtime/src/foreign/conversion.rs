use runmat_types::ForeignCapability;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForeignTransferMode {
    Copy,
    SharedMemorySnapshot,
    Borrow,
    Adopt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForeignConversionConstraints {
    pub compatible_host_layout: bool,
    pub uniquely_owned: bool,
    pub crosses_process_boundary: bool,
    pub provider_resident: bool,
    pub output_can_be_adopted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForeignConversionPlan {
    pub transfer: ForeignTransferMode,
    pub materialize_to_host: bool,
    pub required_capabilities: Vec<ForeignCapability>,
}

pub fn plan_foreign_input(constraints: ForeignConversionConstraints) -> ForeignConversionPlan {
    if constraints.crosses_process_boundary {
        return ForeignConversionPlan {
            transfer: ForeignTransferMode::SharedMemorySnapshot,
            materialize_to_host: constraints.provider_resident,
            required_capabilities: vec![ForeignCapability::Transfer],
        };
    }
    if constraints.compatible_host_layout && constraints.uniquely_owned {
        return ForeignConversionPlan {
            transfer: ForeignTransferMode::Borrow,
            materialize_to_host: constraints.provider_resident,
            required_capabilities: vec![ForeignCapability::Read, ForeignCapability::ZeroCopy],
        };
    }
    ForeignConversionPlan {
        transfer: ForeignTransferMode::Copy,
        materialize_to_host: constraints.provider_resident,
        required_capabilities: vec![ForeignCapability::Read],
    }
}

pub fn plan_foreign_output(constraints: ForeignConversionConstraints) -> ForeignConversionPlan {
    if !constraints.crosses_process_boundary
        && constraints.compatible_host_layout
        && constraints.output_can_be_adopted
    {
        return ForeignConversionPlan {
            transfer: ForeignTransferMode::Adopt,
            materialize_to_host: false,
            required_capabilities: vec![ForeignCapability::Write, ForeignCapability::ZeroCopy],
        };
    }
    ForeignConversionPlan {
        transfer: if constraints.crosses_process_boundary {
            ForeignTransferMode::SharedMemorySnapshot
        } else {
            ForeignTransferMode::Copy
        },
        materialize_to_host: false,
        required_capabilities: vec![ForeignCapability::Write],
    }
}

#[cfg(test)]
mod tests;
