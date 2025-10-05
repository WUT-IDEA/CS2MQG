from collections import Counter, defaultdict
import spacy
from typing import List, Dict, Tuple

class EntityExtractor:
    def __init__(self, use_spacy=True):
        self.use_spacy = use_spacy
        if use_spacy:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                print("spaCy模型未找到，使用基于规则的方法")
                self.use_spacy = False
                self.nlp = None
        else:
            self.nlp = None
    
    def extract_entities_spacy(self, text: str) -> List[str]:
        doc = self.nlp(text)
        entities = []

        for ent in doc.ents:
            if ent.label_ in ['PERSON', 'ORG', 'GPE', 'WORK_OF_ART', 'EVENT', 'FAC',
                            'PRODUCT', 'NORP', 'LOC', 'LAW', 'LANGUAGE', 'MONEY']:
                entities.append(ent.text.strip())

        for chunk in doc.noun_chunks:
            chunk_text = chunk.text.strip()
            if (len(chunk_text.split()) <= 4 and  
                len(chunk_text) > 2 and  
                not chunk_text.isdigit() and  
                not any(word.isdigit() for word in chunk_text.split())):  
                entities.append(chunk_text)

        filtered_entities = []
        for entity in set(entities):
            if len(entity) >= 3:  
                filtered_entities.append(entity)

        return filtered_entities
    
    
    def extract_entities_from_context(self, context_data: List[Dict]) -> Tuple[Dict[str, int], Dict[Tuple[str, str], int]]:
        entity_count = Counter()
        entity_cooccurrence = defaultdict(int)
        
        print(f"开始处理 {len(context_data)} 个样本...")
        
        for idx, item in enumerate(context_data):
            if idx % 100 == 0:
                print(f"已处理 {idx} 个样本...")
                
            context = item.get('context', [])
            all_entities = set()

            for paragraph in context:
                if len(paragraph) >= 2:
                    sentences = paragraph[1] if isinstance(paragraph[1], list) else [paragraph[1]]
                    for sentence in sentences:
                        if isinstance(sentence, str):
                            entities = self.extract_entities_spacy(sentence)
                            all_entities.update(entities)
            
            for entity in all_entities:
                entity_count[entity] += 1
            
            entity_list = list(all_entities)
            for i, entity1 in enumerate(entity_list):
                for entity2 in entity_list[i+1:]:
                    pair = tuple(sorted([entity1, entity2]))
                    entity_cooccurrence[pair] += 1
        
        print(f"提取完成！共找到 {len(entity_count)} 个唯一实体")
        return dict(entity_count), dict(entity_cooccurrence)

