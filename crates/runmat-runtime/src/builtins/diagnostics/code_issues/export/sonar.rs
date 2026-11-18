//! Project report findings to the SonarQube generic external-issue format.
use std::collections::BTreeMap;

use runmat_value::ObjectInstance;
use serde_json::json;

use super::{
    error,
    report::{property, Rows, Severity},
    BuiltinResult, RuntimeContext, StagedCpuCooperation, NAME,
};

pub(super) async fn encode(
    runtime: &RuntimeContext,
    report: &ObjectInstance,
) -> BuiltinResult<Vec<u8>> {
    let mut rules = BTreeMap::new();
    let mut issues = Vec::new();
    let mut cooperation = StagedCpuCooperation::new(Some(runtime), NAME);
    // SonarQube has no in-source suppression marker. A finding suppressed
    // in the original analysis must not be raised again by the importer.
    for row in Rows::from_table(property(report, "Issues")?)?.iter() {
        let row = row?;
        let severity = rules.entry(row.check).or_insert(row.severity);
        *severity = (*severity).max(row.severity);
        let mut location = json!({"message": row.message, "filePath": row.path});
        if let Some(region) = row.region {
            // Sonar columns are optional. The report captures one-based Unicode
            // scalar columns, not the importer’s source-specific column space.
            location["textRange"] =
                json!({"startLine": region.start_line, "endLine": region.end_line});
        }
        issues.push(json!({"ruleId": row.check, "primaryLocation": location}));
        cooperation.completed(1).await?;
    }
    let rules: Vec<_> = rules
        .into_iter()
        .map(|(id, severity)| {
            let (standard, impact) = match severity {
                Severity::Error => ("CRITICAL", "HIGH"),
                Severity::Warning => ("MAJOR", "MEDIUM"),
                Severity::Information => ("INFO", "INFO"),
            };
            json!({
                "id": id,
                "name": id,
                "description": format!("RunMat Code Analyzer check {id}"),
                "engineId": "runmat-code-analyzer",
                "cleanCodeAttribute": "CONVENTIONAL",
                "type": "CODE_SMELL",
                "severity": standard,
                "impacts": [{"softwareQuality": "MAINTAINABILITY", "severity": impact}],
            })
        })
        .collect();
    serde_json::to_vec_pretty(&json!({"rules": rules, "issues": issues})).map_err(error)
}
