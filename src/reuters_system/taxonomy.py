"""Project-defined business hierarchy; this is not Reuters ground truth."""
PARENTS = ['corporate', 'energy', 'agriculture', 'metals', 'economy_finance', 'trade_transport', 'other_business']
GROUPS = {
    'corporate': 'acq earn',
    'energy': 'crude fuel gas heat jet naphtha nat-gas pet-chem propane',
    'agriculture': 'barley carcass castor-oil cocoa coconut coconut-oil coffee copra-cake corn cotton cotton-oil grain groundnut groundnut-oil hog l-cattle lin-oil livestock lumber meal-feed oat oilseed orange palm-oil palmkernel potato rape-oil rapeseed rice rubber rye sorghum soy-meal soy-oil soybean sugar sun-meal sun-oil sunseed tea veg-oil wheat',
    'metals': 'alum copper gold iron-steel lead nickel palladium platinum silver strategic-metal tin zinc',
    'economy_finance': 'bop cpi cpu dfl dlr dmk gnp housing income instal-debt interest ipi jobs lei money-fx money-supply nkr nzdlr rand reserves retail wpi yen',
    'trade_transport': 'ship trade',
    'other_business': '',
}


def taxonomy(labels):
    mapping = {l: p for p, leaves in GROUPS.items() for l in leaves.split()}
    return {'version':'business-v2', 'derived':True, 'parents':PARENTS,
            'leaf_to_parent':{l:mapping.get(l,'other_business') for l in labels},
            'route_map':{p:f'queue.{p}' for p in PARENTS}}


def closure(leaves, tax):
    return sorted({tax['leaf_to_parent'][l] for l in leaves})
