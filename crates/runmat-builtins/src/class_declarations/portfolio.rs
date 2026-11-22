//! Immutable authored Portfolio member metadata shared with its Runtime owner.
//! This subset does not expose a standard class or a callable while the
//! remaining Financial Toolbox property and method contracts are gated.

use runmat_types::{ExternalPropertyDeclaration, PropertyAttributes};

mod call_contract;
pub use call_contract::PortfolioCall;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortfolioProperty {
    Name,
    NumAssets,
    AssetMean,
    AssetCovar,
    InitPort,
    RiskFreeRate,
    LowerBound,
    UpperBound,
    LowerBudget,
    UpperBudget,
    AEquality,
    BEquality,
    AInequality,
    BInequality,
    AssetList,
    DefaultForAssetList,
    UppercaseAssetList,
    BuyCost,
    SellCost,
    GroupMatrix,
    LowerGroup,
    UpperGroup,
    Turnover,
    BoundType,
}

impl PortfolioProperty {
    pub const ALL: [Self; 24] = [
        Self::Name,
        Self::NumAssets,
        Self::AssetMean,
        Self::AssetCovar,
        Self::InitPort,
        Self::RiskFreeRate,
        Self::LowerBound,
        Self::UpperBound,
        Self::LowerBudget,
        Self::UpperBudget,
        Self::AEquality,
        Self::BEquality,
        Self::AInequality,
        Self::BInequality,
        Self::AssetList,
        Self::DefaultForAssetList,
        Self::UppercaseAssetList,
        Self::BuyCost,
        Self::SellCost,
        Self::GroupMatrix,
        Self::LowerGroup,
        Self::UpperGroup,
        Self::Turnover,
        Self::BoundType,
    ];
    pub const VECTORS: [Self; 6] = [
        Self::AssetMean,
        Self::InitPort,
        Self::LowerBound,
        Self::UpperBound,
        Self::BuyCost,
        Self::SellCost,
    ];
    pub const SCALARS: [Self; 4] = [
        Self::RiskFreeRate,
        Self::LowerBudget,
        Self::UpperBudget,
        Self::Turnover,
    ];
    pub const LINEAR: [(Self, Self); 2] = [
        (Self::AEquality, Self::BEquality),
        (Self::AInequality, Self::BInequality),
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Name => "Name",
            Self::NumAssets => "NumAssets",
            Self::AssetMean => "AssetMean",
            Self::AssetCovar => "AssetCovar",
            Self::InitPort => "InitPort",
            Self::RiskFreeRate => "RiskFreeRate",
            Self::LowerBound => "LowerBound",
            Self::UpperBound => "UpperBound",
            Self::LowerBudget => "LowerBudget",
            Self::UpperBudget => "UpperBudget",
            Self::AEquality => "AEquality",
            Self::BEquality => "bEquality",
            Self::AInequality => "AInequality",
            Self::BInequality => "bInequality",
            Self::AssetList => "AssetList",
            Self::DefaultForAssetList => "defaultforAssetList",
            Self::UppercaseAssetList => "uppercaseAssetList",
            Self::BuyCost => "BuyCost",
            Self::SellCost => "SellCost",
            Self::GroupMatrix => "GroupMatrix",
            Self::LowerGroup => "LowerGroup",
            Self::UpperGroup => "UpperGroup",
            Self::Turnover => "Turnover",
            Self::BoundType => "BoundType",
        }
    }

    /// The property metadata used by ordinary stored-member dispatch when
    /// the complete Portfolio class is admitted to the standard registry.
    pub fn declaration(self) -> ExternalPropertyDeclaration {
        ExternalPropertyDeclaration {
            name: self.name().into(),
            attributes: self.attributes(),
        }
    }

    pub fn attributes(self) -> PropertyAttributes {
        PropertyAttributes {
            is_hidden: self.is_asset_list_control(),
            ..PropertyAttributes::default()
        }
    }

    /// Ordinary dot access uses the exact declared property name. Constructor
    /// aliases and normalization do not apply to stored property replacement.
    pub fn stored_member(name: &str) -> Option<(usize, Self)> {
        Self::ALL
            .into_iter()
            .enumerate()
            .find(|(_, property)| property.name() == name)
    }

    const fn is_asset_list_control(self) -> bool {
        matches!(self, Self::DefaultForAssetList | Self::UppercaseAssetList)
    }

    pub fn targets(name: &str) -> ([Self; 2], usize) {
        for property in Self::ALL {
            if property.is_asset_list_control() {
                // These settings are documented as hidden property writes,
                // not as constructor aliases.
                continue;
            }
            let shortcuts: &[&str] = match property {
                Self::NumAssets => &["n", "num"],
                Self::AssetMean => &["mean"],
                Self::AssetCovar => &["covar"],
                Self::RiskFreeRate => &["rfr"],
                Self::LowerBound => &["lb"],
                Self::UpperBound => &["ub"],
                Self::AEquality => &["ae"],
                Self::BEquality => &["be"],
                Self::AInequality => &["ai"],
                Self::BInequality => &["bi"],
                Self::AssetList => &["assetnames", "assets"],
                Self::GroupMatrix => &["group"],
                _ => &[],
            };
            if name.eq_ignore_ascii_case(property.name())
                || shortcuts
                    .iter()
                    .any(|short| name.eq_ignore_ascii_case(short))
            {
                return ([property, property], 1);
            }
        }
        if name.eq_ignore_ascii_case("budget") {
            return ([Self::LowerBudget, Self::UpperBudget], 2);
        }
        ([Self::Name; 2], 0)
    }

    pub fn finite(self, x: f64) -> bool {
        match self {
            Self::LowerBound | Self::LowerBudget | Self::LowerGroup => {
                x.is_finite() || x == f64::NEG_INFINITY
            }
            Self::UpperBound | Self::UpperBudget | Self::UpperGroup => {
                x.is_finite() || x == f64::INFINITY
            }
            Self::Turnover => x.is_finite() && x >= 0.,
            _ => x.is_finite(),
        }
    }
}
