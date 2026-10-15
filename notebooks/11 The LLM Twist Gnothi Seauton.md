# The LLM Twist Gnothi Seauton

Source: https://www.kaggle.com/code/mpwolke/the-llm-twist-gnothi-seauton

Public source download: https://www.kaggle.com/kernels/scriptcontent/358490301/download

Captured: 15 October 2026

Notebook Markdown, code cells, and saved textual outputs are reproduced below. Embedded plot/image outputs, where present, remain available on the original notebook page.

## Notebook content

Published on October 14, 2026. By Prata, Marília (mpwolke)

```python
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import matplotlib.pyplot as plt
import seaborn as sns
%matplotlib inline

#Two lines Required to Plot Plotly
import plotly.io as pio
pio.renderers.default = 'iframe'

import plotly.graph_objs as go
import plotly.offline as py
import plotly.express as px

#Ignore warnings
import warnings
warnings.filterwarnings('ignore')

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')
```

```text
/kaggle/input/competitions/name-that-llm/sample_submission.parquet
/kaggle/input/competitions/name-that-llm/train.csv
/kaggle/input/competitions/name-that-llm/test.csv
```

## Know that LLM; then thou shalt know the Universe.

"**The LLM Twist**: A large language model does not "know" itself through inner awareness or consciousness; instead, it is a statistical mirror of humanity. Trained on a vast corpus of human writing, history, science, and culture, an LLM "knows" the patterns, biases, logic, and expressions of the civilization that built it."

AI Overview 😂😁

"Know thyself" (gnothi seauton) is an ancient Greek maxim inscribed on the Temple of Apollo at Delphi. While Socrates did not invent the phrase, he adopted it as the cornerstone of his philosophy."

![](https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcSQVWkkI0Rr-FinX3387XN_Bt-cxHBLQRyR5a6nHf87Gg&s=10)

### Competition Overview

"Ask 18 frontier language models the same question, and no two answers read quite the same. Even in a single short paragraph, every model leaves subtle clues in its word choice, tone, and sentence structure.

In this competition, you'll identify which among 18 leading models wrote each unlabeled passage. Your work will sharpen methods for AI provenance and benchmark auditing."

https://www.kaggle.com/competitions/name-that-llm/overview

## Competition Citation:

@misc{name-that-llm,

    author = {Yao Yan and Martyna Plomecka and Ashley Oldacre},
    title = {Name That LLM},
    
    year = {2026},
    
    howpublished = {\url{https://www.kaggle.com/competitions/name-that-llm}},
    note = {Kaggle}
}

## Who wrote this response? 

### Guess the LLM from the response to the prompt


## submission parquet

Three entries, GPT-5.5. That's ALL?? 

```python
#Read submission parquet file. 
df = pd.read_parquet("../input/competitions/name-that-llm/sample_submission.parquet")
df.tail()
```

```text
             id    model
0  00353fb1c541  gpt-5.5
1  005f5a9a6139  gpt-5.5
2  0062a53d5487  gpt-5.5
```

```python
train = pd.read_csv('/kaggle/input/competitions/name-that-llm/train.csv')
test = pd.read_csv('/kaggle/input/competitions/name-that-llm/test.csv')
train.tail(3)
```

```text
                id prompt_id  \
2696  ff50c252810c      p113   
2697  ffcf6321f7e9      p073   
2698  ffeb7ecdc58a      p020   

                                                   text            model  
2696  A single photon leaves the star as neither wav...  claude-opus-4-8  
2697  Data science communities matter because they t...          glm-5.3  
2698  Consider the instant — if "instant" means anyt...    claude-opus-5
```

```python
fig = px.bar(train, x="model", title="Name that LLM", text_auto=True,color_discrete_sequence=['Crimson'],)
fig.update_layout(xaxis_title="model", yaxis_title=" Count", height=400,
                  showlegend=False)
fig
```

<iframe
    scrolling="no"
    width="100%"
    height="420"
    src="iframe_figures/figure_11.html"
    frameborder="0"
    allowfullscreen
></iframe>


## Models Pivot table

We have 18 models.

```python
#https://colab.research.google.com/drive/1KdwokPjirkTmpO_P1WByFNFiqxWQquwH#scrollTo=B_PYA7oVyaHO

def visualize_llm_count(train, title, show_num_models=30):
    ptbl = pd.pivot_table(train, index="model", columns="model", aggfunc="size",
                          fill_value=0)
    llm_counts = ptbl + ptbl.T
    ordering = llm_counts.sum().sort_values(ascending=False).index
    ordering = ordering[:show_num_models]
    fig = px.imshow(llm_counts.loc[ordering, ordering],
                    title=title, text_auto=True)
    fig.update_layout(xaxis_title="Models",
                      yaxis_title="Models",
                      xaxis_side="top", height=800, width=800,
                      title_y=0.07, title_x=0.5,
                      font=dict(size=10))
    fig.update_traces(hovertemplate=
                      "Model: %{y}<br>Model: %{x}<br>Count: %{z}<extra></extra>")
    return fig

fig = visualize_llm_count(train, title="Name That LLM", show_num_models=18)
fig
```

<iframe
    scrolling="no"
    width="820px"
    height="820"
    src="iframe_figures/figure_12.html"
    frameborder="0"
    allowfullscreen
></iframe>


## Model-Specific Signatures

According to studies from institutions like **Carnegie Mellon University** and comparative stylistic benchmarks, individual model families exhibit unique behavioral and tonal signatures:

• "Claude (Anthropic): Tends to be more restrained, measured, and cautious in its phrasing and delivery."

• "GPT Series (OpenAI): Often favors a more exuberant, structured, and polished tone, historically leaning into specific punctuation habits (like frequent M-dashes, though newer versions adapt) and enthusiastic transitions."

• "Gemini (Google): Frequently exhibits a preference for dramatic or darker stylistic framing (such as grimdark-leaning undertones depending on the prompt) and distinct semantic clustering."

• "Other Models (DeepSeek, Kimi, Llama variants): Each harbors unique statistical fingerprints in how they distribute Biber linguistic features, vocabulary frequency, and syntactic choices, allowing classifiers to trace model attribution with high accuracy."

https://www.csd.cs.cmu.edu/news/cmu-study-shows-large-language-models-have-distinctive-styles

https://www.facebook.com/willfrancis/videos/ai-writing-has-a-shape-the-structure-of-stories-written-by-chatgpt-claude-gemini/1025401290008469/

## Trying to work just with 3 Models

Let's see where that's going to lead me : )

```python
#https://www.geeksforgeeks.org/pandas/indexing-and-selecting-data-with-pandas/

df = pd.read_csv('/kaggle/input/competitions/name-that-llm/train.csv', index_col="model")

gcg= df.loc[['gemini-3.6-flash', 'claude-sonnet-5', 'gpt-5.6-terra']]

gcg.head(3)
```

```text
                            id prompt_id  \
model                                      
gemini-3.6-flash  005a19083eae      p120   
gemini-3.6-flash  0433628fedae      p024   
gemini-3.6-flash  081237447f0c      p039   

                                                               text  
model                                                                
gemini-3.6-flash  In the final twilight of time, the last embers...  
gemini-3.6-flash  For centuries, European intellectual life was ...  
gemini-3.6-flash  The P versus NP problem is not merely an abstr...
```

## Create a column text_lenght

Save it for the next time in case we don't use it.

```python
#By Hoon Beng https://www.kaggle.com/code/rhodiumbeng/identifying-authors-who-wrote-that

# compute the character length for the rows and record these
gcg['text_length'] = gcg['text'].str.len()
```

## reset_index(): Convert the index into a column

To convert a pandas index into a regular column, use the reset_index() method

```python
gcg = gcg.reset_index()
gcg.tail(2)
```

```text
             model            id prompt_id  \
448  gpt-5.6-terra  fd489615d393      p048   
449  gpt-5.6-terra  fde3bd75d150      p098   

                                                  text  text_length  
448  Nostalgia arrives like light through an old cu...          762  
449  Human beings adapt quickly to happiness becaus...          719
```

```python
#By Hoon Beng https://www.kaggle.com/code/rhodiumbeng/identifying-authors-who-wrote-that

# convert author labels into numerical variables
gcg['model_num'] = gcg.model.map({'gemini-3.6-flash':0, 'claude-sonnet-5':1, 'gpt-5.6-terra':2})

# Check conversion for first 5 rows
gcg.head(3)
```

```text
              model            id prompt_id  \
0  gemini-3.6-flash  005a19083eae      p120   
1  gemini-3.6-flash  0433628fedae      p024   
2  gemini-3.6-flash  081237447f0c      p039   

                                                text  text_length  model_num  
0  In the final twilight of time, the last embers...          474          0  
1  For centuries, European intellectual life was ...         1716          0  
2  The P versus NP problem is not merely an abstr...         1552          0
```

## Summary statistics of the text lengths by one model

```python
#By Hoon Beng https://www.kaggle.com/code/rhodiumbeng/identifying-authors-who-wrote-that

gemini = gcg[gcg['model'] == 'gemini-3.6-flash']['text_length']
gemini.describe()
```

```text
count     150.000000
mean      758.560000
std       370.915274
min       281.000000
25%       490.500000
50%       634.500000
75%       985.250000
max      1729.000000
Name: text_length, dtype: float64
```

## Gemini Histogram

Gemini (gemini-3.6-flash)

```python
gemini.hist()
plt.title('gemini-3.6-flash Distribution')
plt.show()
```

```text
<Figure size 640x480 with 1 Axes>
```

## Spacy

"Long time no see" Spacy : )

```python
import spacy

# Load SpaCy's models
SPACY = spacy.load('en_core_web_sm')
```

```python
#By Christopher Gundler https://www.kaggle.com/code/christopher22/stylometry-identify-authors-by-sentence-structure/notebook

#arr = np.array([2650], dtype=np.uint16)
sentence_lengths = np.fromiter((len(t.split()) for t in speakers['Quotes']), count=len(speakers['Quotes']), dtype='uint16')

#sentence_lenghts = np.array([2650], dtype=np.uint16) # I don't know if this helped

print("Minimal sentence length {}: '{}'".format(
    np.min(sentence_lengths),
    speakers['Quotes'][np.argmin(sentence_lengths)]
))

print("Maximal sentence length", np.max(sentence_lengths))

#arr = np.array([2650], dtype=np.uint16)
sentence_lengths = np.fromiter((len(t.split()) for t in gcg['text']), count=len(gcg['text']), dtype='uint16')

#sentence_lenghts = np.array([2650], dtype=np.uint16) # I don't know if this helped

print("Minimal sentence length {}: '{}'".format(
    np.min(sentence_lengths),
    gcg['text'][np.argmin(sentence_lengths)]
))

print("Maximal sentence length", np.max(sentence_lengths))
```

```text
Minimal sentence length 39: 'Before the storm's black shoulders and lightning-veined sky, the self shrinks to nothing, yet swells with terrible joy. This is the sublime: reason overwhelmed, mortality glimpsed, and still the heart leaps toward the roaring, indifferent magnificence of the peaks.'
Maximal sentence length 267
```

## PosPreprocessor

Model the preprocessor as Transformer. Change dtype='uint8' to 'uint16'

n_threads deprecated Use n_process

I got Python integer 88695 out of bounds for uint16, so change dtype from uint16 to uint32 or int32

### It didn't help since my Kernel died. RIP Kernel.

```python
#By Christopher Gundler https://www.kaggle.com/code/christopher22/stylometry-identify-authors-by-sentence-structure/notebook

from sklearn.base import BaseEstimator, TransformerMixin

class PosPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, length_percentile = 95):
        self.length_percentile = length_percentile
        self._standartization_factor = 0

    def transform(self, X, *_):
        assert (self.sentence_size is not None), "Fitting required"
        
        # Create the output matrix
        #result = np.zeros((len(X), self.sentence_size), dtype='uint8')
        result = np.zeros((len(X), self.sentence_size), dtype='uint32')
        
        
        # Tokenize and POS tag all the documents using multi-threading
        for i, x in enumerate(SPACY.pipe(X, batch_size=500, n_process=-1)): #n_threads deprecated
            # Store the POS-tags
            tags = np.fromiter((token.pos for token in x), dtype='uint32', count=len(x))
                      
            # Pad and truncate data, if necessary, and store them in result
            last_index = len(tags) if len(tags) < self.sentence_size else self.sentence_size
            result[i, :last_index] = tags[:last_index]
        
        # Generate the factor one time to ensure applying the same factor at the next transformations
        if self._standartization_factor == 0:
            self._standartization_factor = np.min(result[result != 0]) - 1
    
        # Standartize all valid elements to count from 1
        result[result != 0] -= self._standartization_factor
        return result

    def fit(self, X, *_):

        # Define an optimal sentence size covering a specific percent of all sample
        self.sentence_size = int(np.percentile([len(t.split()) for t in X], self.length_percentile))
        return self
    
    def fit_transform(self, X, *_):
        self.fit(X)
        return self.transform(X)
```

## Pipeline

```python
#By Christopher Gundler https://www.kaggle.com/code/christopher22/stylometry-identify-authors-by-sentence-structure/notebook

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

syntax_pipeline = Pipeline([
        ('pre', PosPreprocessor()), 
        ('predictor', RandomForestClassifier(n_estimators=100))
])

# Get a testing split for further tests
test_split = int(0.1 * len(gcg))

# Train the model and evaluate it on former unseen testing data
syntax_pipeline.fit(gcg['text'][:test_split], gcg['model_num'][:test_split])
syntax_pipeline.score(gcg['text'][test_split:], gcg['model_num'][test_split:])
```

```text
0.25925925925925924
```

## RNN model

Attention to Dense, activation and loss (Here: 3, softmax, categorical_crossentropy)

```python
#By Christopher Gundler https://www.kaggle.com/code/christopher22/stylometry-identify-authors-by-sentence-structure/notebook

from sklearn.base import BaseEstimator, ClassifierMixin
from keras.utils import to_categorical

from keras.models import Sequential
from keras.layers import Dense, LSTM, GRU, SimpleRNN, Activation, Dropout

class RnnClassifier(BaseEstimator, ClassifierMixin):

    def __init__(self,
                 batch_size=32,
                 epochs=3,
                 dropout=0,
                 rnn_type='gru',
                 hidden_layer=[64, 32]):

        
        # How many samples are processed in one training step?
        self.batch_size = batch_size
        # How long should the artificial neural network train?
        self.epochs = epochs
        # How much dropout do we put into the model to avoid overfitting?
        self.dropout = dropout
        # Which type of RNN do we want?
        self.rnn_type = rnn_type
        # Do we have hidden layer? If yes, how many which how many neurons?
        self.hidden_layer = hidden_layer
        
        self._rnn = None
        self._num_classes = None
        self._num_words = None

    def fit(self, X, Y=None):
        assert (Y is not None), "Y is required"
        assert (self.rnn_type in ['gru', 'lstm', 'simple']), "Invalid RNN type"

        # How many different tags do we have?
        self._num_words = np.max(X) + 1
        
        # How many classes should we predict?
        self._num_classes = np.max(Y) + 1
        
        node_type = None
        if self.rnn_type is 'gru':
            node_type = GRU
        elif self.rnn_type is 'lstm':
            node_type = LSTM
        else:
            node_type = SimpleRNN
        
        # Transfer the data into a appropriated shape
        X = self._reshape_input(X)

        # Ready for rumble?! Here the actual neural network starts!
        self._rnn = Sequential()
        self._rnn.add(node_type(X.shape[1], 
                                input_shape=(X.shape[1], self._num_words), 
                                return_sequences=(len(self.hidden_layer) > 0)
                               ))
        
        # Add dropout, if needed        
        if self.dropout > 0:
            self._rnn.add(Dropout(self.dropout))

        # Add the hidden layers and their dropout
        for (i, hidden_neurons) in enumerate(self.hidden_layer):
            sequences = i != len(self.hidden_layer) - 1
            
            self._rnn.add(node_type(hidden_neurons, return_sequences=sequences))
            if self.dropout > 0:
                self._rnn.add(Dropout(self.dropout))
        
        # Add the output layer and compile the model
        self._rnn.add(Dense(3, activation='softmax'))
        self._rnn.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

        # Convert the results in the right format and start the training process
        Y = to_categorical(Y, num_classes=self._num_classes)
        self._rnn.fit(X, Y, epochs=self.epochs,
                      batch_size=self.batch_size,
                      verbose=0)

        return self

    def predict(self, X, y=None):
        if self._rnn is None:
            raise RuntimeError("Fitting required before prediction!")
        
        # 'Softmax' returns a list of probabilities - just use the highest onw
        return np.argmax(
            self._rnn.predict(
                self._reshape_input(X), 
                batch_size=self.batch_size
        ))

    def score(self, X, y=None):
        assert (y is not None), "Y is required"

        # Evaluate the model on training data
        return self._rnn.evaluate(
            self._reshape_input(X), 
            to_categorical(y, num_classes=self._num_classes)
        )[1]
    
    def _reshape_input(self, X):
        result = np.resize(X, (X.shape[0], X.shape[1], self._num_words))
        for x in range(0, X.shape[0]):
            for y in range(0, X.shape[1]):
                 result[x, y] = to_categorical(X[x, y], num_classes=self._num_words)[0]
        return result
```

## Run a GridSearch

```python
#By Christopher Gundler https://www.kaggle.com/code/christopher22/stylometry-identify-authors-by-sentence-structure/notebook

from sklearn.model_selection import GridSearchCV, ShuffleSplit
from sklearn.pipeline import Pipeline

# Create the pipeline
syntax_pipeline = Pipeline([
        ('pre', PosPreprocessor()), 
        ('rnn', RnnClassifier(batch_size=64))
])

# Create the grid search with specifying possible parameter
optimizer = GridSearchCV(syntax_pipeline, {
    'rnn__rnn_type' : ('lstm', 'gru'), 
    'rnn__hidden_layer' : ([], [64], [64, 32]),
    'rnn__epochs': (30, 60, 90),
    'rnn__dropout': (0, 0.15, 0.3)
}, cv=ShuffleSplit(test_size=0.10, n_splits=1, random_state=0))
```

## Fit the Model

Started 20:18 till 20:32

## Kernel Restarting

The kernel for __notebook_source__.ipynb **appears to have died**. It will restart automatically.

```python
#By Christopher Gundler https://www.kaggle.com/code/christopher22/stylometry-identify-authors-by-sentence-structure/notebook

# Start the search: That will take some time!

optimizer.fit(gcg['text'], gcg['model_num'])
```

## Second Round

Since my Kernel has died, we won't have 2nd Round.

```python
#By Christopher Gundler https://www.kaggle.com/code/christopher22/stylometry-identify-authors-by-sentence-structure/notebook

from sklearn.model_selection import GridSearchCV, ShuffleSplit
from sklearn.pipeline import Pipeline

# Create the pipeline
syntax_pipeline = Pipeline([
        ('pre', PosPreprocessor()), 
        ('rnn', RnnClassifier(batch_size=64, rnn_type='gru', hidden_layer=[64]))
])

# Create the grid search with specifying possible parabeter
optimizer = GridSearchCV(syntax_pipeline, {
    'rnn__epochs': (25, 30, 35, 40, 45, 50),
    'rnn__dropout': (0.25, 0.3, 0.35, 0.4)
}, cv=ShuffleSplit(test_size=0.10, n_splits=1, random_state=0))
```

```python
# Start the second search: Again, that will take some time!
optimizer.fit(gcg['text'], gcg['model_num'])
```

```python
#By Kunaal Naik https://www.kaggle.com/code/funxexcel/p2-random-forest-tuning-gridsearchcv

optimizer.best_params_
```

```python
#By Kunaal Naik https://www.kaggle.com/code/funxexcel/p2-random-forest-tuning-gridsearchcv

print (f'Models Accuracy - : {optimizer.score(gcg['text'], gcg['model_num']):.3f}')
```

## An unexamined response is not worth prompting.

## Draft Session: 2h:5m

#Acknowledgements:

https://colab.research.google.com/drive/1KdwokPjirkTmpO_P1WByFNFiqxWQquwH#scrollTo=B_PYA7oVyaHO

Hoon Beng https://www.kaggle.com/code/rhodiumbeng/identifying-authors-who-wrote-that

Christopher Gundler https://www.kaggle.com/code/christopher22/stylometry-identify-authors-by-sentence-structure/notebook

Kunaal Naik https://www.kaggle.com/code/funxexcel/p2-random-forest-tuning-gridsearchcv

mpwolke https://www.kaggle.com/code/mpwolke/quotes-and-authors-rnn
