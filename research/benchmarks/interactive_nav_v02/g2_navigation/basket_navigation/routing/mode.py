"""Route from R02 geometric feasibility alone. Missing plans are not free space."""
def choose(decision, stages):
    sets = decision['sets']
    if not stages and sets['guard'] == sets['nominal'] == [[]]:
        return 'navigate'
    if [] not in sets['guard'] and (stages or (sets['guard'] and sets['nominal'] and [] not in sets['nominal'])):
        return 'interact'
    return 'unresolved'
