"""Lightweight shared defaults; importing these does not load model libraries."""
DISEASES = ('dr', 'glaucoma', 'amd', 'myopia', 'cataract', 'dme')
THRESHOLDS = {'dr': 0.377, 'glaucoma': 0.458, 'amd': 0.052, 'myopia': 0.063, 'cataract': 0.670, 'dme': 0.177}


def parse_auth_enabled(value='false'):
    value = str(value).strip().lower()
    if value in ('true', '1', 'yes', 'on'):
        return True
    if value in ('false', '0', 'no', 'off', ''):
        return False
    raise ValueError('FUNDUS_AUTH_ENABLED must be true or false')
