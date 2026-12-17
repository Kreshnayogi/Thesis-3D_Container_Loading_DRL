import json

def test_sort():
    with open('sample_m3beam.json') as f:
        data = json.load(f)
    
    items = data['bins'][0].get('items', [])
    for idx in [14, 23, 13]:
        A = items[idx]
        Ax0, Ay0, Az0 = A.get('position', [A.get('x',0), A.get('y',0), A.get('z',0)])
        Ax1, Ay1, Az1 = Ax0 + A['l'], Ay0 + A['w'], Az0 + A['h']
        cx = Ax0 + A['l']/2
        cy = Ay0 + A['w']/2
        cz = Az0 + A['h']/2
        d = 0.433 * cx - 0.75 * cy + 0.5 * cz
        print(f"Item {idx}: color={A.get('family_id', 0) % 6} depth={d}")

test_sort()
