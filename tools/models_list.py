import json
for m in json.load(open('models/registry.json'))['models']:
    print(m['name'],'|',m['type'],'|',m.get('status',''))
