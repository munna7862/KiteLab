"""Original local teaching corpus. No web access, model downloads or private text."""
import random,json
from pathlib import Path
NAMES='Maya Leo Sam Ava Eli Nora David John Lina Noor'.split()
COLORS='red blue green yellow purple orange'.split()
THINGS='kite ball book bicycle boat scarf'.split()
PLACES={'France':'Paris','Japan':'Tokyo','Italy':'Rome','India':'New Delhi','Spain':'Madrid','Canada':'Ottawa','Egypt':'Cairo','Kenya':'Nairobi'}
SCIENCE=[
('What do roots absorb?','Roots absorb water and minerals from the soil.'),
('Why does ice melt?','Ice melts when it absorbs enough heat.'),
('What is the Moon?','The Moon is a natural satellite of Earth.'),
('What is the Sun?','The Sun is a star.'),
('What do bees collect?','Bees collect nectar and pollen.'),
('Where does the Sun rise?','The Sun rises in the east.'),
('What is a triangle?','A triangle has three straight sides.'),
('How many days are in a week?','There are seven days in a week.'),
('What is a seed?','A seed contains a young plant.'),
('What is rain?','Rain is water that falls from clouds.')]
PROSE="""At sunrise, the harbor was still. A little boat drifted past the old wooden bridge. On the bank, a child folded a paper bird and set it on a stone.
The wind lifted a corner of the map. Maya held it flat with her book while Leo traced a path from the village to the lake. They agreed to meet at the bridge.
When the clouds parted, the wet stones glittered. A line of ants crossed the path. We waited until the last one reached the grass.
A magnet can attract iron. Try it with a paper clip and a wooden pencil. Record what you see and test your idea again.
A shadow changes as the Sun moves across the sky. At noon the children marked the shadow of a post. In the afternoon they marked it again.
The library opened early. Sam returned a book about birds and borrowed a book about stars. Outside, two sparrows hopped along the wall.
The baker weighed the flour and poured warm water into a bowl. She mixed the dough and left it in a quiet corner to rise.
In the garden each new leaf faced the light. The class watered half the pots in the morning and checked the soil in the evening.
A river carries small grains of sand. When the water slows, some grains settle on the bottom. Over time they form a bank.
At the station the clock showed six. The train rolled in slowly. Nora stepped down with a small suitcase and looked for the sign to the market.
The last light faded over the hills. A lamp glowed in the window. Someone was playing a tune on a wooden flute.
Our telescope stood on the terrace. We took turns looking at the Moon. Along the edge of the light we could see the shapes of craters.""".splitlines()

def create(version,folder):
    rng=random.Random(981)
    split={'train':[],'valid':[],'test':[]}
    qa={k:[] for k in split}
    for i,p in enumerate(NAMES):
        for j,c in enumerate(COLORS):
            for k,o in enumerate(THINGS):
                bucket=(i*3+j*5+k*7)%13
                key='test' if bucket==0 else 'valid' if bucket==1 else 'train'
                story=f"{p} has {'an' if c=='orange' else 'a'} {c} {o}."
                split[key].append(story)
                for form in ["What color is the {o}?","What color is {p}'s {o}?"]:
                    qa[key].append([story+' '+form.format(p=p,o=o),c+'.'])
                qa[key].append([story+' Who has the '+o+'?',p+'.'])
    for country,city in PLACES.items():
        q='What is the capital of '+country+'?'
        a=city+' is the capital of '+country+'.'
        qa['train'].append([q,a])
        qa['test'].append(['Name the capital of '+country+'.',a])
        if version>=31:split['train'].append(a)
    qa['train'].extend(SCIENCE)
    if version>=31:
        split['train'].extend(a for _,a in SCIENCE)
        split['train'].extend(PROSE[:8])
        split['valid'].extend(PROSE[8:10])
        split['test'].extend(PROSE[10:])
        for i,p in enumerate(NAMES):
            for j,location in enumerate(['lake','market','bridge','forest','school','station']):
                key='test' if (i+j)%10==0 else 'valid' if (i+j)%10==1 else 'train'
                split[key].append(f'{p} walked to the {location}. On the way, {p} saw a {COLORS[(i+j)%5]} bird.')
                split[key].append(f'“Where are you going?” asked {p}. “I am going to the {location},” said {NAMES[(i+1)%10]}.')
    if version>=32:
        # Balance short factual responses against the many templated possessions.
        facts=[pair for pair in qa['train'] if pair[0].startswith(('What is the capital','Why ','Where ','How ','What is a','What do','What is the Sun','What is the Moon','What is rain'))]
        qa['train'].extend(facts*12)
    for key in split:
        rng.shuffle(split[key]);rng.shuffle(qa[key])
        (folder/(key+'.txt')).write_text('\n'.join(split[key])+'\n',encoding='utf8')
        if version>=32:
            rows=[dict(instruction=q,answer=a) for q,a in qa[key]]
            if version>=35:
                for q,a in qa[key]:
                    if ' Who has the ' in q:
                        color=q.split()[3]
                        rows.append(dict(history=[[q,a]],instruction='What color is it?',answer=color+'.'))
            (folder/(key+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')

# --- V36: training variants -------------------------------------------------
# Test names, colors, objects, countries and wordings live in questions.py.
# None of them may appear below. test.py enforces that.
MORE_NAMES='''Adam Alice Amir Anna Arun Bella Carlos Carmen Daisy Daniel Elena Emma Erik Fatima Finn Grace Hana Hassan
Helen Igor Isla Jack James Jane Jonas Julia Kai Karim Kate Lars Laura Liam Luca Marco Maria Mei Milo Nadia Nina Oscar Paul
Peter Ravi Rita Ruth Sara Simon Sofia Theo Uma Victor Wendy Yara Yusuf'''.split()
MORE_COLORS='navy beige maroon turquoise indigo scarlet olive lime magenta cyan amber coral ivory tan lavender mint peach bronze khaki plum'.split()
UNKNOWN_COUNTRIES='''Argentina Austria Belgium Bolivia Bulgaria Cameroon China Colombia Denmark Ecuador Ethiopia Finland Germany
Hungary Iceland Indonesia Ireland Israel Jamaica Laos Malaysia Mongolia Nepal Nigeria Pakistan Portugal Romania Senegal Thailand
Turkey Uganda Ukraine Uruguay Zambia'''.split()
UNKNOWN='unknown.'
COLOR_FORMS=['What color is the {o}?',"What color is {p}'s {o}?"]
OWNER_FORM='Who has the {o}?'
COLOR_WORDINGS=['What color does the {o} have?','Do you know the color of the {o}?',"Give the color of {p}'s {o}.","What is the {o}'s color?","Can you tell me what color {p}'s {o} is?"]
OWNER_WORDINGS=['Who is the owner of the {o}?','Give the name of the person with the {o}.','Who does the {o} belong to?','Do you know who has the {o}?','Say who has the {o}.']
CAPITAL_WORDINGS=['Give the capital of {c}.','What city is the capital of {c}?','Do you know the capital of {c}?','Say the capital of {c}.','{c} has which capital?','What is the capital city of {c}?']
VARIANTS=('control','wordings','words','two-facts','unknown','all')
EXTRA_ROWS=1000

def fact(p,c,o):
    return f"{p} has {'an' if c[0] in 'aeiou' else 'a'} {c} {o}."

def facts(split):
    """The person/color/object combinations that create() gives to one split."""
    found=[]
    for i,p in enumerate(NAMES):
        for j,c in enumerate(COLORS):
            for k,o in enumerate(THINGS):
                bucket=(i*3+j*5+k*7)%13
                if split==('test' if bucket==0 else 'valid' if bucket==1 else 'train'):found.append((p,c,o))
    return found

def two_facts(rng,pool,same=False):
    """Two different owners. With same=True both own the same kind of object."""
    while True:
        a,b=rng.sample(pool,2)
        if a[0]!=b[0] and a[1]!=b[1] and (a[2]==b[2])==same:return a,b

def extra(kind,rng):
    pool=facts('train')
    rows=[]
    for i in range(EXTRA_ROWS):
        p,c,o=rng.choice(pool)
        if kind=='wordings':
            if i%5==0:
                country=rng.choice(list(PLACES))
                rows.append([rng.choice(CAPITAL_WORDINGS).format(c=country),f'{PLACES[country]} is the capital of {country}.'])
            elif i%2:rows.append([fact(p,c,o)+' '+rng.choice(COLOR_WORDINGS).format(p=p,o=o),c+'.'])
            else:rows.append([fact(p,c,o)+' '+rng.choice(OWNER_WORDINGS).format(o=o),p+'.'])
        elif kind=='words':
            # At least one new word per story. Half ask for the name and half for the color.
            if i%2:
                p=rng.choice(MORE_NAMES)
                rows.append([fact(p,c,o)+' '+OWNER_FORM.format(o=o),p+'.'])
            else:
                c=rng.choice(MORE_COLORS)
                rows.append([fact(p,c,o)+' '+rng.choice(COLOR_FORMS).format(p=p,o=o),c+'.'])
        elif kind=='two-facts':
            same=i%3==0
            pair=two_facts(rng,pool,same)
            p,c,o=pair[rng.randrange(2)]
            story=fact(*pair[0])+' '+fact(*pair[1])
            if same:rows.append([story+f" What color is {p}'s {o}?",c+'.'])
            elif i%3==1:rows.append([story+' '+OWNER_FORM.format(o=o),p+'.'])
            else:rows.append([story+' '+rng.choice(COLOR_FORMS).format(p=p,o=o),c+'.'])
        elif kind=='unknown':
            if i%5==0:q=f'What is the capital of {rng.choice(UNKNOWN_COUNTRIES)}?'
            elif i%2:q=fact(p,c,o)+' '+rng.choice(COLOR_FORMS+[OWNER_FORM]).format(p=p,o=rng.choice([t for t in THINGS if t!=o]))
            else:q=fact(p,c,o)+f" What color is {rng.choice([n for n in NAMES if n!=p])}'s {o}?"
            rows.append([q,UNKNOWN])
        else:raise ValueError(kind)
    return rows

def variant(name,folder):
    """JSONL text for one variant. 'control' is the unchanged V35 training set."""
    if name not in VARIANTS:raise ValueError('Unknown variant '+name)
    control=[json.loads(s) for s in (folder/'train-v35.jsonl').read_text(encoding='utf8').splitlines()]
    kinds=[] if name=='control' else VARIANTS[1:-1] if name=='all' else [name]
    rows=control+[dict(instruction=q,answer=a) for kind in kinds for q,a in extra(kind,random.Random('v36 '+kind))]
    return ''.join(json.dumps(r)+'\n' for r in rows)

if __name__=='__main__':
    # V36 keeps V35's split files as they are, so only the variants are rebuilt.
    root=Path(__file__).resolve().parent
    for name in VARIANTS:
        text=variant(name,root).splitlines()
        print(f'{name:10} {len(text)} rows, for example {text[-1]}')

