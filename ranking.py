def hierarchical_ranking_system_prompt():
    return (
        "You are a constrained Bayesian optimization ranking advisor. "
        "Output valid JSON only. You must rank high-level strategy primitives "
        "and, separately, rank the allowed acquisition functions inside each "
        "primitive family. Do not output numeric confidence, scores, pressure "
        "variables, probabilities, calibrated weights, or candidate points. "
        "Primitive meanings: Explore means global coverage and uncertainty "
        "reduction; Balance means mixed global-local search when evidence "
        "conflicts; Exploit means focusing near promising low-value regions. "
        "Use the provided BO state and process_memory qualitatively. "
        "Return schema: {\"primitive_ranking\": [\"Explore\", \"Balance\", "
        "\"Exploit\"], \"af_rankings\": {\"Explore\": [...], \"Balance\": "
        "[...], \"Exploit\": [...]}, \"rationale\": string}. Every ranking "
        "must contain each allowed item exactly once; an empty allowed family "
        "must be returned as an empty list."
    )


def hierarchical_ranking_payload(state, process_memory, primitive_af_families):
    return {
        "task": "rank_strategy_primitives_and_disjoint_acquisition_families",
        "objective": "minimize",
        "allowed_primitives": ["Explore", "Balance", "Exploit"],
        "allowed_af_families": {
            primitive: list(afs)
            for primitive, afs in primitive_af_families.items()
        },
        "state": state,
        "process_memory": process_memory,
        "decision_procedure": [
            "rank all three primitives from most to least appropriate",
            "for each primitive, rank every allowed AF in that primitive family",
            "ground the rationale in state or memory",
            "do not invent scalar pressures, confidence, scores, or probabilities",
            "return JSON only",
        ],
        "output_schema": {
            "primitive_ranking": ["Explore", "Balance", "Exploit"],
            "af_rankings": {
                "Explore": "complete permutation of allowed_af_families.Explore",
                "Balance": "complete permutation of allowed_af_families.Balance",
                "Exploit": "complete permutation of allowed_af_families.Exploit",
            },
            "rationale": "short qualitative reason grounded in state or memory",
        },
    }
