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

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    create(int(root.name[1:]),root)

