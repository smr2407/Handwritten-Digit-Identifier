from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import simpleSplit
import json
s=json.load(open('scores.json'))
c=Canvas('DLTask2.pdf',pagesize=(595,842))
c.setTitle('DLTask2 | Comparing tree classifiers')
dark='#113B32'
green='#207759'
def txt(x,y,string,size=11,b=False,color=dark):
    c.setFillColor(color);c.setFont('Helvetica-Bold' if b else 'Helvetica',size);c.drawString(x,842-y,string)
def page(n,title):
    c.setFillColor('#F7F8F2');c.rect(0,0,595,842,fill=1,stroke=0)
    txt(44,49,'DLTask2    /    MACHINE LEARNING                                      CLASSIFICATION    /    0'+str(n),10,True,green)
    txt(44,105,title,29,True)
    txt(44,809,'TREE ENSEMBLES     /     SCIKIT-LEARN 1.8.0',9,True,green)
    txt(494,809,f'{n}   /   3',10,True)
def para(y,t,w=505,x=44):
    for line in simpleSplit(t,'Helvetica',12,w):
        txt(x,y,line,12);y+=17
def head(y,t):txt(44,y,t,16,True,green)
page(1,'Can a tree read handwriting?')
para(143,'The goal is to identify a single handwritten digit from 0 to 9. Each image in the scikit-learn Digits dataset becomes a row of 64 pixel intensities ranging from 0 to 16. Each row has a known digit label.')
samples=json.load(open('samples.json'))['train']
for j in range(10):
    a=next(x for x,y in samples if y==j)
    for i,v in enumerate(a):
        c.setFillColorRGB(.06+.71*v/16,.23+.73*v/16,.19+.35*v/16)
        c.rect(44+j*51+i%8*5.3,590-i//8*5.3,5.4,5.4,fill=1,stroke=0)
    txt(61+j*51,309,str(j),10,True)
head(357,'01   Decision tree')
para(383,'At each node, CART tests pixel thresholds and chooses the split with the largest drop in weighted Gini impurity. Gini equals one minus the sum of squared class proportions. A node with two equally common digits scores 0.5. Splitting it into two pure leaves reduces impurity to zero. A deep tree can memorize training examples.')
head(488,'02   Bagging')
para(514,'Each of 100 trees gets a bootstrap sample of 1,437 rows, drawn with replacement. Some images appear multiple times and others are omitted. Averaging the leaf probabilities reduces variance when the trees make different errors.')
head(599,'03   AdaBoost')
para(625,'Up to 100 depth-four trees train in sequence. After each round, misclassified images gain relative weight. More accurate learners receive more say in the final weighted vote. This can help with difficult examples, but mislabeled images may attract too much weight.')
head(710,'04   Random forest')
para(736,'The forest adds feature sampling to bagging. Each split normally considers eight random pixels out of 64. This helps the 100 trees discover different patterns instead of repeatedly relying on the same bright pixel.')
c.showPage()
page(2,'Comparing the four models')
para(143,'We split 1,797 images into 1,437 training and 360 test examples, preserving digit proportions. All models used the same five shuffled, stratified folds within training. The split, folds and classifiers used seed 42.')
head(224,'Selection metric   /   mean validation macro F1')
para(252,'For each digit, F1 is the harmonic mean of precision and recall. Macro F1 averages all ten scores equally. The bars show the mean across folds. The spread is one standard deviation across folds, in percentage points.')
for j,r in enumerate(s['rows']):
    y=337+40*j
    txt(44,y,r['name'],12,True)
    for v,col in [(1,'#DFE6DC'),(r['mean'],green if j==3 else '#88B4A0')]:
        c.setFillColor(col);c.rect(155,842-y-2,270*v,12,fill=1,stroke=0)
    txt(438,y,'%.2f%%  +/-  %.2f'%(r['mean']*100,r['sd']*100),11,True)
head(519,'Final evaluation   /   refit on all training rows')
for j,row in enumerate([['Classifier','Train accuracy','Test accuracy','Test macro F1']]+[[r['name']]+[f'{r[k]:.2%}' for k in ['train','test','f1']] for r in s['rows']]):
    for x,v in zip([44,190,319,445],row):txt(x,556+j*29,v,11,j==0 or j==4)
para(718,'All models reached 100% training accuracy. The single tree dropped 17.50 percentage points on the test set. Bagging reduced that gap to 7.50 points, consistent with averaging reducing sensitivity to individual training examples.')
c.showPage()
page(3,'Why choose random forest?')
para(143,'Random forest scored 97.27% on validation macro F1, about 1.07 percentage points above AdaBoost. It won on four of five folds. We selected it before scoring the test set to preserve an independent check of the decision.')
head(228,'The runner-up got one more test image right')
para(255,'AdaBoost correctly classified 347 of 360 digits, compared with 346 for the forest. A single split cannot establish a consistent advantage. Changing the winner after inspecting these scores would turn the test set into another selection step.')
head(345,'Where the forest went wrong')
errors=[(x,y,p) for (x,y),p in zip(json.load(open('samples.json'))['test'],__import__('joblib').load('model.joblib').predict([a for a,b in json.load(open('samples.json'))['test']])) if y==8 and p!=8]
for j,(a,y,p) in enumerate(errors):
    for i,v in enumerate(a):
        c.setFillColorRGB(.06+.71*v/16,.23+.73*v/16,.19+.35*v/16)
        c.rect(45+j*104+i%8*9,461-i//8*9,9.1,9.1,fill=1,stroke=0)
    txt(46+j*104,468,'8 read as '+str(p),11,True)
para(501,'Five of the 14 errors came from eights. The model recognized 30 of 35 eights, giving 85.71% recall. The examples above show how much stroke shape varies at low resolution.')
head(579,'When to use this model')
para(606,'The forest suits small, fixed-size digit images with nonlinear pixel interactions. A single tree is easier to audit. For photographs, shifted drawings or unfamiliar writers, collect representative examples and evaluate again. The split here is by image, so it does not establish performance on entirely new writers.')
head(705,'Sources and further reading')
for j,(label,path) in enumerate([('Decision trees','modules/tree'),('Ensemble methods','modules/ensemble'),('Digits dataset','modules/generated/sklearn.datasets.load_digits')]):
    url='https://scikit-learn.org/stable/'+path+'.html'
    txt(44,730+j*19,label,10,True);txt(155,730+j*19,url,9);c.linkURL(url,(44,109-j*19,550,122-j*19))
c.save()
