"""Verify the canonical molecular inputs for the shared split and five OOF runs."""
from pathlib import Path
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[1]
CHEM = ROOT / 'data/chem'
TASKS = ['NR-AR','NR-AR-LBD','NR-AhR','NR-Aromatase','NR-ER','NR-ER-LBD','NR-PPAR-gamma',
         'SR-ARE','SR-ATAD5','SR-HSE','SR-MMP','SR-p53']
COLUMNS = ['inchikey','smiles_canon',*TASKS]


def check_group(frames, reference):
    indexed = reference.set_index('inchikey')
    scaffolds = []
    for frame in frames:
        assert frame.inchikey.is_unique
        expected = indexed.loc[frame.inchikey].reset_index()
        assert_frame_equal(frame[COLUMNS].reset_index(drop=True), expected[COLUMNS], check_dtype=False)
        scaffolds.append(set(expected.scaffold))
    for i in range(3):
        for j in range(i):
            assert scaffolds[i].isdisjoint(scaffolds[j]), 'Scaffold overlap across partitions'


def check_features(pack, cohort, roles, masked_test=False):
    np.testing.assert_array_equal(pack['ids'], cohort.inchikey)
    np.testing.assert_array_equal(pack['tasks'], TASKS)
    x = pack['bio']
    assert x.shape == (len(cohort), 978) and np.isfinite(x).all()
    for role, count in zip(('train', 'valid', 'test'), (906, 302, 302)):
        idx = pack[role]
        assert len(idx) == count
        np.testing.assert_array_equal(np.sort(idx), np.flatnonzero(roles == role))
        labels = pack['y'][idx]
        if masked_test and role == 'test':
            assert np.isnan(labels).all()
        else:
            np.testing.assert_array_equal(labels, cohort.iloc[idx][TASKS].to_numpy())


def main():
    assignments = pd.read_csv(CHEM/'single/compound_assignments.csv')
    frames = [pd.read_csv(ROOT/'data'/('chem/single' if p == 'train' else 'shared/single')/f'split_{p}.csv') for p in ('train','valid','test')]
    assert [len(x) for x in frames] == [6538,302,302]
    for part, frame in zip(('train','valid','test'), frames):
        assert set(frame.inchikey) == set(assignments.loc[assignments.partition.eq(part),'inchikey'])
    check_group(frames,assignments)
    with np.load(ROOT/'data/bio/single/fit_data.npz') as z:
        metadata=pd.read_csv(ROOT/'data/shared/single/compound_metadata.csv')
        check_features(z, metadata, metadata.partition, masked_test=True)
        for role, frame in zip(('train', 'valid', 'test'), frames):
            ids = set(metadata.loc[metadata.partition == role, 'inchikey'])
            assert ids <= set(frame.inchikey)
    print('PASS single:', [len(x) for x in frames])
    cohort = pd.read_csv(ROOT/'data/shared/oof/cohort.csv')
    pool = pd.read_csv(CHEM/'oof/chem.csv')
    assert cohort.inchikey.is_unique and pool.inchikey.is_unique
    roles = pd.read_csv(ROOT/'data/shared/oof/compound_assignments.csv').set_index('inchikey')
    assert roles.index.is_unique and set(roles.index) == set(cohort.inchikey)
    for i in range(5):
        folder = CHEM/f'oof/fold_{i}'
        frames = [pd.read_csv(folder/'split_train.csv'),
                  pd.read_csv(ROOT/f'data/shared/oof/fold_{(i + 1) % 5}.csv'),
                  pd.read_csv(ROOT/f'data/shared/oof/fold_{i}.csv')]
        check_group(frames,pool)
        with np.load(ROOT/f'data/bio/oof/fold_{i}/base.npz') as base:
            check_features(base, cohort, roles.loc[cohort.inchikey, f'fold_{i}'])
            assert 'bits' not in base.files
            for p, frame in zip(('valid','test'),frames[1:]):
                assert_frame_equal(frame,cohort.iloc[base[p]].reset_index(drop=True))
            assert set(cohort.inchikey.iloc[base['train']]) <= set(frames[0].inchikey)
        held = set(frames[1].scaffold)|set(frames[2].scaffold)
        assert set(frames[0].inchikey) == set(pool.loc[~pool.scaffold.isin(held),'inchikey'])
        print(f'PASS fold_{i}:', [len(x) for x in frames])
    print('PASS. SMILES, labels, missing values, membership and scaffold separation verified.')


if __name__ == '__main__':
    main()
