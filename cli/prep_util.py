import re


def remove_punctuation(string):
    tokens = re.findall(r'\s+|\S+', string)
    ascii_punct = [*range(33,47), *range(58, 65), *range(91, 97), *range(123, 127)]
    for i in range(len(tokens)):
        for c in tokens[i]:                                    
            val = ord(c)                                       
            if val in ascii_punct:               
                tokens[i] = tokens[i].replace(c, '')           
                
    return ''.join(tokens)                                     
    
                                                               
def remove_stop_words(tokens, stopwords):                      
    return list(filter(lambda x: x not in stopwords and x != '', tokens))  
    
                                                               
def get_stop_words():                                          
    with open("data/stopwords.txt") as stop_file:              
        stopwords = stop_file.read().splitlines()              
        
    return stopwords      
