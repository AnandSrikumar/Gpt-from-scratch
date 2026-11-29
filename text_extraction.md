# Text extraction


we have 4 categories

1. Novels: English novels that has some good story, dialogues etc.
2. Programming: Books on python programming
3. tech: Some tech books like system design, computer organization, etc
4. Convo: Facebook posts -> comments and replies

## Extraction strategy 

Use pymupdf to extract the books. Each category need to be cleaned differenly

1. Novels: Clean the line breaks. Ex: Ana\nnd --> it goes `Anand`
2. programming and tech: Don't reflow the text.
3. Convo: clean special characters, line breaks and extra spaces.

## lld

### Gather files

iterate the training data, create a map

files = {"novel": [...], "programming": [...], "tech": [...]}

### Factoriees

1. pdf: Use pymupdf to extract the text from a pdf
2. docx: Use python-docx to extract the text from a document

1. reflow_text: Clean the novels


## pymupdf structure

extract the pdf with `to_json`. This gives a nice json strcuture of the pdf. 
the below are the types of items we discovered and need to extract.

1. section-header
2. list-item
3. table
4. text

`text` is straight forward, iterate the textlines->spans and concat all the `text` field from the spans. You have to check the `origin` key for the y axis, if the Y axis of previous item is bigger than 2.0 of the current y axis concat with `"\n"+text` else `" "+text` 
