import json, pandas as pd
import eksperimen_svm as svm
tr, va, te = svm.load('train'), svm.load('valid'), svm.load('test')
out = {}
for s in ['A', 'B']:
    res, pred = svm.run(s, tr, va, te)
    out[s] = res
    pd.DataFrame({'text': te.text, 'label': te.label, 'pred': pred}).to_csv(f'hasil/svm_pred_{s}.csv', index=False)
    print(s, round(res['uji_asli']['macro_f1'], 4))
json.dump(out, open('hasil/svm_AB_hasil.json', 'w'), indent=2)