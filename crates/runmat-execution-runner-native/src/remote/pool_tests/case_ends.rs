//! What a sweep says about each of its cases when one of them, a person, a limit or a lost worker
//! ends the work of all.

use runmat_execution::CancellationReason;
use runmat_execution_artifact::ProgramExecutionResponse;

use super::shared_tasks::{task, Behavior, Run, DIAGNOSTIC, LIMIT};
use super::*;
use crate::analysis_task_pool::{
    begin_analysis_batch, delivered_attempt, AnalysisTaskPool, RemoteAnalysisTaskPool,
};
use crate::remote::exact_structural_study::{
    composition, sequence_error_composition, RemoteExactStructuralStudyComposition as Composition,
};
use crate::remote::exact_structural_sweep::end_of_case;
use crate::remote::pool_execution::RemotePoolExecutionResult;
use crate::remote::worker_loss::WORKER_LOST;

/// Solve one task as a case does, and return the end of the case.
async fn case(
    pool: Arc<RemotePoolDriver>,
    program: ProgramExecutionRequest,
    mut submission: TaskSubmission,
    deadline_unix_millis: Option<u64>,
) -> Composition {
    submission.request.deadline_unix_millis = deadline_unix_millis;
    let solve = async {
        let mut tasks = RemoteAnalysisTaskPool::new(Arc::clone(&pool));
        let wave = begin_analysis_batch(&mut tasks, &[submission.request.id]).await?;
        let ends = tasks
            .execute_batch(wave.admit(vec![(program, submission)])?)
            .await?;
        delivered_attempt(
            &ends[0].response,
            ends[0].attempt.as_ref(),
            ends[0].failure.as_ref(),
        )
        .map(|_| ())
    };
    let error = solve.await.expect_err("no case succeeds");
    end_of_case(&pool, Ok(sequence_error_composition(&pool, error))).unwrap()
}

/// Run the cases on one worker each until all have ended. `intervene` starts when all run.
async fn ends(
    names: &[&str],
    deadline_unix_millis: Option<u64>,
    intervene: impl FnOnce(&Arc<RemotePoolDriver>),
) -> (Run, Vec<Composition>) {
    let workers = u32::try_from(names.len()).unwrap();
    let run = Run::new(workers, Behavior::ByName, &executable_bundle().await).await;
    let start = |name: &str| {
        let pool = Arc::clone(&run.pool);
        let submission = submission(pool.scope_id(), pool.pool_id(), task(name), run.artifact);
        tokio::spawn(case(
            pool,
            run.program.clone(),
            submission,
            deadline_unix_millis,
        ))
    };
    // A case that fails or loses its worker starts last, when all others compute.
    let mut cases = Vec::new();
    for (index, name) in names.iter().enumerate() {
        cases.push(start(name));
        if index + 1 < names.len() {
            while run.runs.lock().unwrap().len() <= index {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        }
    }
    let all = futures::future::join_all(cases);
    tokio::pin!(all);
    let mut intervene = Some(intervene);
    let compositions = tokio::time::timeout(LIMIT, async {
        loop {
            if run.runs.lock().unwrap().len() == names.len() {
                if let Some(intervene) = intervene.take() {
                    intervene(&run.pool);
                }
            }
            tokio::select! {
                ended = &mut all => break ended,
                _ = tokio::time::sleep(Duration::from_millis(5)) => run.pool.tick().unwrap(),
            }
        }
    })
    .await
    .expect("no case waits forever");
    let compositions = compositions
        .into_iter()
        .map(|ended| ended.unwrap())
        .collect();
    (run, compositions)
}

/// A case of the run that starts its next task now.
async fn late_case(run: &Run) -> Composition {
    let pool = Arc::clone(&run.pool);
    let submission = submission(pool.scope_id(), pool.pool_id(), task("late"), run.artifact);
    case(pool, run.program.clone(), submission, None).await
}

fn is_cancelled(end: &Composition) -> bool {
    matches!(end, Composition::Cancelled)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_case_is_cancelled_when_a_person_or_the_time_limit_ends_the_run() {
    let names = ["first", "second", "is lost when cancelled"];
    let (run, cases) = ends(&names, None, |pool| {
        pool.cancel(CancellationReason::User).unwrap();
    })
    .await;
    assert!(cases.iter().all(is_cancelled), "{cases:?}");
    let late = late_case(&run).await;
    assert!(is_cancelled(&late), "{late:?}");
    // Whatever a step reports after the cancel can be a consequence of it.
    let step = crate::NativeExecutionError::Protocol("a step was interrupted".into());
    let step = sequence_error_composition(&run.pool, step);
    assert!(is_cancelled(&step), "{step:?}");

    let deadline = std::time::SystemTime::now() + Duration::from_millis(500);
    let deadline = deadline.duration_since(std::time::UNIX_EPOCH).unwrap();
    let deadline = u64::try_from(deadline.as_millis()).unwrap();
    let (_, cases) = ends(&["first", "second"], Some(deadline), |_| ()).await;
    assert!(cases.iter().all(is_cancelled), "{cases:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failing_case_keeps_its_reason_and_the_others_are_cancelled() {
    let names = ["first", "is lost when cancelled", "fails"];
    let (run, cases) = ends(&names, None, |_| ()).await;
    assert!(cases[..2].iter().all(is_cancelled), "{cases:?}");
    assert!(
        matches!(&cases[2], Composition::Failed(reason) if reason.contains(DIAGNOSTIC)),
        "{cases:?}"
    );
    // The work that another case still had to start, to share or to mesh says nothing about it.
    let late = late_case(&run).await;
    assert!(is_cancelled(&late), "{late:?}");
    let shared = [task("is lost when cancelled")];
    let refused = run.pool.refuse_unfinished_tasks(&shared, &shared);
    let geometry = end_of_case(&run.pool, Err(refused.unwrap_err())).unwrap();
    assert!(is_cancelled(&geometry), "{geometry:?}");
    let mesh = RemotePoolExecutionResult::without_objects(ProgramExecutionResponse::Failure {
        message: "native task was cancelled".into(),
    });
    let mesh = composition(&run.pool, Ok(mesh));
    assert!(is_cancelled(&mesh), "{mesh:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lost_worker_is_the_reason_of_its_case() {
    let (_, cases) = ends(&["first", "is lost"], None, |_| ()).await;
    assert!(is_cancelled(&cases[0]), "{cases:?}");
    assert!(
        matches!(&cases[1], Composition::Indeterminate(reason) if reason == WORKER_LOST),
        "{cases:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_uncertain_end_that_nobody_asked_for_stays_indeterminate() {
    let (run, _) = ends(&["first", "is lost"], None, |_| ()).await;
    // The lost task was marked by the cancel that followed; its own end stays the reason.
    let error = crate::NativeExecutionError::Protocol("the worker does not answer".into());
    let end = sequence_error_composition(&run.pool, error);
    assert!(
        matches!(&end, Composition::Indeterminate(reason) if reason.contains("does not answer")),
        "{end:?}"
    );
}
