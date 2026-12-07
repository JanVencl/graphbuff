//! Building the stream of a `MATCH` from its steps.

use super::*;

pub(super) fn build_match<'a>(ex: &'a Executor<'_>, input: BoxStream<'a>, plan: &'a MatchPlan, optional: bool) -> BoxStream<'a> {
    let mut scope = input.scope().clone();
    let in_width = scope.len();
    for n in &plan.named {
        scope.add(n);
    }
    let keep = scope.len();
    for h in &plan.hidden {
        scope.add(h);
    }
    let out_scope = Scope::from_names(scope.names()[..keep].iter().cloned())
        .expect("scope names are unique");
    let cache = JoinCache::default();
    if optional {
        return Box::new(OptionalStream {
            input,
            plan,
            scope: out_scope,
            inner: scope,
            in_width,
            cache,
            current: None,
            pending: VecDeque::new(),
            input_done: false,
        });
    }
    let width = scope.len();
    let widened: BoxStream<'a> = Box::new(Map {
        input,
        scope: scope.clone(),
        f: move |row: &mut Row| row.resize(width, Value::Null),
    });
    let steps = build_steps(ex, widened, &plan.steps, &scope, &cache);
    Box::new(Map {
        input: steps,
        scope: out_scope,
        f: move |row: &mut Row| row.truncate(keep),
    })
}

pub(super) fn build_steps<'a>(
    ex: &'a Executor<'_>,
    mut s: BoxStream<'a>,
    steps: &'a [Step],
    scope: &Scope,
    cache: &JoinCache,
) -> BoxStream<'a> {
    let slot = |name: &str| scope.get(name).expect("planned variables are in scope");
    for step in steps {
        s = match step {
            Step::NodeStart { var, node, start } => Box::new(Expanding::new(
                s,
                scope.clone(),
                NodeStartStep {
                    scope: scope.clone(),
                    slot: slot(var),
                    var,
                    node,
                    start,
                    row: Vec::new(),
                    cands: None,
                },
            )),
            Step::RelSeek {
                rel,
                left,
                right,
                pattern,
                left_node,
                right_node,
                dir,
                sources,
                composite,
                used,
            } => Box::new(Expanding::new(
                s,
                scope.clone(),
                RelSeekStep {
                    scope: scope.clone(),
                    rel: slot(rel),
                    left: slot(left),
                    left_var: left,
                    right: slot(right),
                    right_var: right,
                    pattern,
                    left_node,
                    right_node,
                    dir: *dir,
                    sources,
                    composite,
                    used: used.iter().map(|u| slot(u)).collect(),
                    row: Vec::new(),
                    cands: None,
                    pending: None,
                },
            )),
            Step::Expand {
                from,
                rel,
                to,
                pattern,
                node,
                dir,
                rel_bound,
                to_bound,
                used,
                reversed,
                distinct,
            } => {
                let common = ExpandCommon {
                    scope: scope.clone(),
                    from: slot(from),
                    rel: slot(rel),
                    rel_var: rel,
                    to: slot(to),
                    to_var: to,
                    pattern,
                    node,
                    dir: *dir,
                    rel_bound: *rel_bound,
                    to_bound: *to_bound,
                    used: used.iter().map(|u| slot(u)).collect(),
                };
                match pattern.length {
                    Some(VarLength { min, max }) if *distinct => Box::new(Expanding::new(
                        s,
                        scope.clone(),
                        PruneExpandStep {
                            c: common,
                            min,
                            max,
                            row: Vec::new(),
                            found: Vec::new().into_iter(),
                        },
                    )),
                    None => Box::new(Expanding::new(
                        s,
                        scope.clone(),
                        ExpandStep {
                            c: common,
                            row: Vec::new(),
                            adj: None,
                            only: None,
                        },
                    )),
                    Some(VarLength { min, max }) => Box::new(Expanding::new(
                        s,
                        scope.clone(),
                        VarExpandStep {
                            c: common,
                            min,
                            max,
                            reversed: *reversed,
                            row: Vec::new(),
                            stack: Vec::new(),
                            rels: Vec::new(),
                            visit: None,
                        },
                    )),
                }
            }
            Step::BuildPath { var, nodes, rels } => Box::new(PathStream {
                input: s,
                target: slot(var),
                nodes: nodes.iter().map(|n| slot(n)).collect(),
                rels: rels.iter().map(|(r, v)| (slot(r), *v)).collect(),
            }),
            Step::Join {
                right,
                keys,
                left_rels,
                right_rels,
                ..
            } => {
                let mut copy: Vec<usize> = right.iter().flat_map(Step::binds).map(slot).collect();
                copy.sort_unstable();
                copy.dedup();
                Box::new(Expanding::new(
                    s,
                    scope.clone(),
                    JoinStep {
                        scope: scope.clone(),
                        right,
                        keys,
                        left_rels: left_rels.iter().map(|r| slot(r)).collect(),
                        right_rels: right_rels.iter().map(|r| slot(r)).collect(),
                        copy,
                        cache: cache.clone(),
                        id: step as *const Step as usize,
                        built: None,
                        row: Vec::new(),
                        used: Vec::new(),
                        group: None,
                        pos: 0,
                        left_keys: Vec::new(),
                    },
                ))
            }
            Step::ShortestPath {
                from,
                to,
                rel,
                path,
                pattern,
                dir,
                all,
                used,
                predicates,
            } => {
                let (min, max) = match pattern.length {
                    None => (1, Some(1)),
                    Some(VarLength { min, max }) => (min, max),
                };
                Box::new(Expanding::new(
                    s,
                    scope.clone(),
                    ShortestStep {
                        scope: scope.clone(),
                        from: slot(from),
                        from_var: from,
                        to: slot(to),
                        to_var: to,
                        rel: slot(rel),
                        list: pattern.length.is_some(),
                        path: path.as_deref().map(slot),
                        pattern,
                        dir: *dir,
                        all: *all,
                        min,
                        max,
                        used: used.iter().map(|u| slot(u)).collect(),
                        predicates,
                        row: Vec::new(),
                        found: Vec::new().into_iter(),
                    },
                ))
            }
            Step::VectorSearch(search) => Box::new(Expanding::new(
                s,
                scope.clone(),
                VectorSearchStep {
                    scope: scope.clone(),
                    search,
                    key: profile_key(step),
                    var: slot(&search.var),
                    score: search.score.as_deref().map(slot),
                    row: Vec::new(),
                    found: Vec::new().into_iter(),
                },
            )),
            Step::Filter(w) => Box::new(FilterStream {
                input: s,
                predicate: w,
            }),
        };
        if ex.profile.is_some() {
            s = Profiled::wrap(s, profile_key(step));
        }
    }
    s
}
