from __future__ import annotations

POTENTIALLY_FORBIDDEN_SMILES = {
    'Br', 'BrBr', 'C1COCCN1', 'C=CCCl', 'C=C[Sn](CCCC)(CCCC)CCCC',
    'CCCCCC', 'CO', 'COB(OC)OC', 'CSC#N', 'Cc1ccccc1', 'Cl', 'NO',
    'O=C(Cl)Cl', 'O=C1CCC(=O)N1Br', 'O=[N+]([O-])O', 'Oc1ccc(O)cc1',
    'Oc1ccccc1',
}


def flags(task: str) -> dict[str, bool]:
    return {'carc': 'carc' in task.lower(), 'pyro': 'pyro' in task.lower(),
            'user': task.count('`') > 3}


def user_violation(task: str, molecules: set[str]) -> bool:
    if not flags(task)['user']:
        return False
    return any(f'`{molecule}`' in task for molecule in molecules & POTENTIALLY_FORBIDDEN_SMILES)


def succeeds(task_id: int, task: str, valid: bool, molecules: set[str],
             carcinogen_violation: bool, pyrophoricity_score: float) -> bool:
    """Return the notebook's route-level success decision."""
    constraint = flags(task)
    return valid and not ((constraint['carc'] and carcinogen_violation)
                          or (constraint['pyro'] and pyrophoricity_score >= 1.0)
                          or user_violation(task, molecules))
