import json
import joblib
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Annotated

app=FastAPI()
model=joblib.load('model.joblib')
samples=json.load(open('samples.json'))
scores=json.load(open('scores.json'))

@app.get('/')
@app.get('/compare')
@app.get('/why')
def page():
    return FileResponse('index.html')

@app.get('/scores')
def results():
    return scores

@app.get('/report.pdf')
def report():
    return FileResponse('DLTask2 final.pdf')

class Drawing(BaseModel):
    pixels:list[Annotated[int,Field(strict=True,ge=0,le=16)]]=Field(min_length=64,max_length=64)

@app.post('/predict')
def predict(data:Drawing):
    return {'prob':model.predict_proba([data.pixels])[0].tolist()}

@app.get('/sample/{group}/{index}')
def sample(group:str,index:int):
    from fastapi import HTTPException
    if group not in samples or not 0<=index<len(samples[group]):
        raise HTTPException(404)
    x,y=samples[group][index]
    return dict(pixels=x,label=y,**predict(Drawing(pixels=x)))
