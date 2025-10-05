import json
import multiprocessing
import random
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
from dataclasses import dataclass
import spacy
import numpy as np
import cupy

generator = None

class GraphBasedCounterfactualGenerator:
    def __init__(self, use_gpu=True):
        self._setup_spacy(use_gpu)

        self.spacy_entity_mapping = {
            'PERSON': 'person',
            'ORG': 'organization',
            'GPE': 'location',
            'LOC': 'location',
            'WORK_OF_ART': 'work',
            'PRODUCT': 'work',
            'DATE': 'temporal',
            'TIME': 'temporal',
            'MONEY': 'temporal',
            'PERCENT': 'concept',
            'NORP': 'organization',
            'FACILITY': 'location',
            'EVENT': 'concept',
            'LANGUAGE': 'concept'
        }

        self.replacement_library = defaultdict(list)
        self.attribute_library = defaultdict(dict)

        self.similarity_cache = {
            'entity_similarities': {},     
            'attribute_similarities': {}    
        }
    
    def _setup_spacy(self, use_gpu=True):
        if use_gpu:
            try:
                if cupy.cuda.is_available():
                    spacy.require_gpu()
                    print("✅ spaCy GPU加速已启用")
                else:
                    print("⚠️ 未检测到GPU，使用CPU模式")
            except Exception as e:
                print(f"⚠️ GPU加速启用失败，使用CPU模式: {e}")

        self.nlp = spacy.load("en_core_web_lg")

        if use_gpu and cupy.cuda.is_available():
            try:
                disabled_pipes = ['tagger', 'parser', 'attribute_ruler', 'lemmatizer', 'ner']
                for pipe in disabled_pipes:
                    if pipe in self.nlp.pipe_names:
                        self.nlp.disable_pipes(pipe)

                print(f"🚀 GPU优化完成，激活的管道: {self.nlp.pipe_names}")
            except Exception as e:
                print(f"⚠️ GPU管道优化失败: {e}")
    
    @staticmethod
    def chunk_data(data: List, chunk_size: int) -> List[List]:
        """将数据分成数据块"""
        return [data[i:i + chunk_size] for i in range(0, len(data), chunk_size)]
    
    @staticmethod
    def process_single_sample_worker(sample_data: Dict) -> Tuple[set, Dict, Dict]:
        try:
            import spacy
            import os

            os.environ['CUDA_VISIBLE_DEVICES'] = ''
            spacy.require_cpu()

            nlp = spacy.load("en_core_web_lg")

            spacy_entity_mapping = {
                'PERSON': 'person', 'ORG': 'organization', 'GPE': 'location',
                'LOC': 'location', 'WORK_OF_ART': 'work', 'PRODUCT': 'work',
                'DATE': 'temporal', 'TIME': 'temporal', 'MONEY': 'temporal',
                'PERCENT': 'concept', 'NORP': 'organization', 'FACILITY': 'location',
                'EVENT': 'concept', 'LANGUAGE': 'concept'
            }

            entities = set()
            replacement_library = defaultdict(list)
            attribute_library = defaultdict(dict)

            key_entities = GraphBasedCounterfactualGenerator._extract_key_entities_worker(
                sample_data['analysis_result'])
            context_entities = GraphBasedCounterfactualGenerator._extract_context_entities_worker(
                sample_data['context'], nlp)

            sample_entities = set(key_entities).union(set(context_entities))
            entities.update(sample_entities)

            for entity in sample_entities:
                entity_type = GraphBasedCounterfactualGenerator._classify_entity_type_worker(
                    entity, nlp, spacy_entity_mapping)
                if entity_type:
                    if entity not in replacement_library[entity_type]:
                        replacement_library[entity_type].append(entity)

                GraphBasedCounterfactualGenerator._extract_single_sample_attributes_worker(
                    sample_data, entity, attribute_library, nlp)

            return entities, dict(replacement_library), dict(attribute_library)

        except Exception as e:
            print(f"处理单个样本时出错: {e}")
            return set(), {}, {}

    @staticmethod
    def _extract_single_sample_attributes_worker(sample_data: Dict, entity: str,
                                               attribute_library: Dict, nlp):
        context = sample_data.get('context', [])
        for paragraph in context:
            if len(paragraph) >= 2:
                sentences = paragraph[1] if isinstance(paragraph[1], list) else [paragraph[1]]
                for sentence in sentences:
                    if isinstance(sentence, str) and entity in sentence:
                        doc = nlp(sentence)

                        import re
                        years = re.findall(r'\b(19|20)\d{2}\b', sentence)
                        for year in years:
                            if entity not in attribute_library:
                                attribute_library[entity] = {}
                            if 'year' not in attribute_library[entity]:
                                attribute_library[entity]['year'] = []
                            if year not in attribute_library[entity]['year']:
                                attribute_library[entity]['year'].append(year)

                        verbs = []
                        for token in doc:
                            if token.pos_ == 'VERB' and token.dep_ not in ['aux', 'auxpass']:
                                verb_lemma = token.lemma_.lower()
                                verbs.append(verb_lemma)

                        for verb in verbs:
                            if entity not in attribute_library:
                                attribute_library[entity] = {}
                            if 'relations' not in attribute_library[entity]:
                                attribute_library[entity]['relations'] = []
                            if verb not in attribute_library[entity]['relations']:
                                attribute_library[entity]['relations'].append(verb)

    @staticmethod
    def process_chunk_worker(chunk_data: List[Dict]) -> Tuple[set, Dict, Dict]:
        try:
            import spacy
            import os

            os.environ['CUDA_VISIBLE_DEVICES'] = ''
            spacy.require_cpu()

            nlp = spacy.load("en_core_web_lg")

            spacy_entity_mapping = {
                'PERSON': 'person', 'ORG': 'organization', 'GPE': 'location',
                'LOC': 'location', 'WORK_OF_ART': 'work', 'PRODUCT': 'work',
                'DATE': 'temporal', 'TIME': 'temporal', 'MONEY': 'temporal',
                'PERCENT': 'concept', 'NORP': 'organization', 'FACILITY': 'location',
                'EVENT': 'concept', 'LANGUAGE': 'concept'
            }

            all_entities = set()
            replacement_library = defaultdict(list)
            attribute_library = defaultdict(dict)

            for result in chunk_data:
                key_entities = GraphBasedCounterfactualGenerator._extract_key_entities_worker(
                    result['analysis_result'])
                context_entities = GraphBasedCounterfactualGenerator._extract_context_entities_worker(
                    result['context'], nlp)

                chunk_entities = set(key_entities).union(set(context_entities))
                all_entities.update(chunk_entities)

            for entity in all_entities:
                entity_type = GraphBasedCounterfactualGenerator._classify_entity_type_worker(
                    entity, nlp, spacy_entity_mapping)
                if entity_type:
                    if entity not in replacement_library[entity_type]:
                        replacement_library[entity_type].append(entity)

                GraphBasedCounterfactualGenerator._extract_attributes_worker(
                    chunk_data, entity, attribute_library, nlp)

            return all_entities, dict(replacement_library), dict(attribute_library)

        except Exception as e:
            print(f"处理数据块时出错: {e}")
            return set(), {}, {}
    
    @staticmethod
    def _extract_key_entities_worker(analysis_result: Dict) -> List[str]:
        key_entities = []

        for metric, nodes in analysis_result['central_nodes'].items():
            for node_info in nodes:
                if isinstance(node_info, list) and len(node_info) >= 2:
                    entity, score = node_info[0], node_info[1]
                    if (entity not in key_entities and
                        score > 10 and  
                        len(entity) > 2 and  
                        not entity.lower() in ['the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'who', 'which', 'that', 'she', 'he', 'it', 'they', 'we', 'you', 'i']):
                        key_entities.append(entity)

        return key_entities
    
    @staticmethod
    def _extract_context_entities_worker(context: List, nlp) -> List[str]:
        entities = set()

        context_parts = []
        for paragraph in context:
            if len(paragraph) >= 2:
                sentences = paragraph[1] if isinstance(paragraph[1], list) else [paragraph[1]]
                for sentence in sentences:
                    if isinstance(sentence, str):
                        context_parts.append(sentence)

        combined_text = ' '.join(context_parts)

        doc = nlp(combined_text)
        for ent in doc.ents:
            entities.add(ent.text)

        return list(entities)
    
    @staticmethod
    def _classify_entity_type_worker(entity: str, nlp, spacy_entity_mapping: Dict) -> Optional[str]:
        doc = nlp(entity)
        for ent in doc.ents:
            if ent.text == entity:
                return spacy_entity_mapping.get(ent.label_, 'concept')
        return None
    
    @staticmethod
    def _extract_attributes_worker(chunk_data: List[Dict], entity: str,
                                 attribute_library: Dict, nlp):
        for result in chunk_data:
            context = result.get('context', [])
            for paragraph in context:
                if len(paragraph) >= 2:
                    sentences = paragraph[1] if isinstance(paragraph[1], list) else [paragraph[1]]
                    for sentence in sentences:
                        if isinstance(sentence, str) and entity in sentence:
                            doc = nlp(sentence)

                            import re
                            years = re.findall(r'\b(19|20)\d{2}\b', sentence)
                            for year in years:
                                if entity not in attribute_library:
                                    attribute_library[entity] = {}
                                if 'year' not in attribute_library[entity]:
                                    attribute_library[entity]['year'] = []
                                if year not in attribute_library[entity]['year']:
                                    attribute_library[entity]['year'].append(year)

                            verbs = []
                            for token in doc:
                                if token.pos_ == 'VERB' and token.dep_ not in ['aux', 'auxpass']:
                                    verb_lemma = token.lemma_.lower()
                                    verbs.append(verb_lemma)

                            for verb in verbs:
                                if entity not in attribute_library:
                                    attribute_library[entity] = {}
                                if 'relations' not in attribute_library[entity]:
                                    attribute_library[entity]['relations'] = []
                                if verb not in attribute_library[entity]['relations']:
                                    attribute_library[entity]['relations'].append(verb)
    
    def load_entity_knowledge(self, analysis_results: List[Dict],num_processes: Optional[int] = None):
        if not analysis_results:
            return

        if num_processes is None:
            num_processes = min(multiprocessing.cpu_count(), 32)  

        print(f"🚀 使用 {num_processes} 个进程进行并行处理单个样本...")

        all_entities = set()
        replacement_library_temp = defaultdict(list)
        attribute_library_temp = defaultdict(dict)

        import multiprocessing as mp
        from tqdm import tqdm

        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=num_processes, maxtasksperchild=1) as pool:
            with tqdm(total=len(analysis_results), desc="样本处理进度") as pbar:
                for sample_entities, sample_replacements, sample_attributes in pool.imap_unordered(self.process_single_sample_worker, analysis_results):
                    try:
                        all_entities.update(sample_entities)

                        for entity_type, entities in sample_replacements.items():
                            replacement_library_temp[entity_type].extend(entities)

                        for entity, attrs in sample_attributes.items():
                            if entity not in attribute_library_temp:
                                attribute_library_temp[entity] = {}
                            for attr_type, attr_values in attrs.items():
                                if attr_type not in attribute_library_temp[entity]:
                                    attribute_library_temp[entity][attr_type] = []
                                if isinstance(attr_values, list):
                                    attribute_library_temp[entity][attr_type].extend(attr_values)
                                else:
                                    if attr_values not in attribute_library_temp[entity][attr_type]:
                                        attribute_library_temp[entity][attr_type].append(attr_values)

                        pbar.update(1)

                    except Exception as e:
                        print(f"❌ 处理样本时出错: {e}")

        for entity_type, entities in replacement_library_temp.items():
            self.replacement_library[entity_type] = list(set(entities))

        for entity, attrs in attribute_library_temp.items():
            if entity not in self.attribute_library:
                self.attribute_library[entity] = {}
            for attr_type, attr_values in attrs.items():
                if attr_type not in self.attribute_library[entity]:
                    self.attribute_library[entity][attr_type] = []
                if isinstance(attr_values, list):
                    self.attribute_library[entity][attr_type] = list(set(attr_values))
                else:
                    if attr_values not in self.attribute_library[entity][attr_type]:
                        self.attribute_library[entity][attr_type].append(attr_values)
    
    def load_entity_library_from_file(self, file_path: str):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                entity_data = json.load(f)
            
            self.replacement_library = defaultdict(list, entity_data.get('replacement_library', {}))
            
            self.attribute_library = defaultdict(dict, entity_data.get('attribute_library', {}))
            
            
        except FileNotFoundError:
            print(f"⚠️ 实体知识库文件 {file_path} 不存在，需要重新构建")
            return False
        except Exception as e:
            print(f"❌ 加载实体知识库时出错: {e}")
            return False
        
        return True

    def _calculate_entity_similarities_cpu_fallback(self, valid_entities, entity_vectors,
                                                  similarities, similarity_threshold, total_entity_pairs):
        import numpy as np

        vectors_list = []
        for entity in valid_entities:
            vec = entity_vectors[entity]
            if hasattr(vec, 'get'):
                vec = vec.get()
            vectors_list.append(vec)
        vectors = np.array(vectors_list, dtype=np.float32)

        print(f"    📊 CPU向量化计算 {len(valid_entities)}x{len(valid_entities)} 相似度矩阵...")

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        normalized_vectors = vectors / norms

        similarity_matrix = np.dot(normalized_vectors, normalized_vectors.T)

        for i, entity1 in enumerate(valid_entities):
            similarities['entity_similarities'][entity1] = {}

            for j, entity2 in enumerate(valid_entities):
                if i != j:
                    similarity = float(similarity_matrix[i, j])
                    if similarity > similarity_threshold:
                        similarities['entity_similarities'][entity1][entity2] = similarity
                        total_entity_pairs += 1

        return total_entity_pairs

    def _calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        doc1 = self.nlp(text1)
        doc2 = self.nlp(text2)

        if doc1 and doc2 and doc1.has_vector and doc2.has_vector:
            similarity = doc1.similarity(doc2)
            return float(similarity)  

        return 0.0

    def _calculate_batch_similarity_gpu(self, texts1: List[str], texts2: List[str]) -> List[float]:
        try:
            import cupy as cp

            similarities = []
            vectors1 = []
            vectors2 = []

            for text1, text2 in zip(texts1, texts2):
                doc1 = self.nlp(text1)
                doc2 = self.nlp(text2)

                if doc1.has_vector and doc2.has_vector:
                    vec1 = doc1.vector
                    vec2 = doc2.vector

                    if not hasattr(vec1, 'device'):  
                        vectors1.append(cp.array(vec1))
                        vectors2.append(cp.array(vec2))
                    else:  
                        vectors1.append(cp.asarray(vec1))
                        vectors2.append(cp.asarray(vec2))
                else:
                    vectors1.append(cp.zeros(300)) 
                    vectors2.append(cp.zeros(300))

            if vectors1 and vectors2:
                vec1_batch = cp.stack(vectors1)
                vec2_batch = cp.stack(vectors2)

                vec1_norm = vec1_batch / cp.linalg.norm(vec1_batch, axis=1, keepdims=True)
                vec2_norm = vec2_batch / cp.linalg.norm(vec2_batch, axis=1, keepdims=True)

                cos_sim = cp.sum(vec1_norm * vec2_norm, axis=1)

                similarities = cos_sim.get().tolist()
            else:
                similarities = [0.0] * len(texts1)

            return similarities

        except ImportError:
            print("⚠️ CuPy不可用，回退到CPU模式")
            return [self._calculate_semantic_similarity(t1, t2) for t1, t2 in zip(texts1, texts2)]
        except Exception as e:
            print(f"GPU批处理相似度计算失败，回退到CPU模式: {e}")
            return [self._calculate_semantic_similarity(t1, t2) for t1, t2 in zip(texts1, texts2)]

    def calculate_all_similarities_fast(self, batch_size, similarity_threshold) -> Dict[str, Dict]:
        from collections import defaultdict

        similarities = {
            'entity_similarities': {},
            'attribute_similarities': defaultdict(dict)
        }

        print("🚀 快速计算实体相似度...")
        total_entity_pairs = 0

        for entity_type, entities in self.replacement_library.items():
            unique_entities = list(set(entities))
            if len(unique_entities) < 2:
                continue

            from tqdm import tqdm
            entity_vectors = {}
            valid_entities = []

            for entity in unique_entities:
                doc = self.nlp(entity)
                if doc and doc.has_vector:
                    entity_vectors[entity] = doc.vector
                    valid_entities.append(entity)

            if len(valid_entities) < 2:
                continue

            print(f"    [{entity_type}] GPU加速计算 {len(valid_entities)} 个实体...")

            try:
                import cupy as cp

                if len(valid_entities) < 10:
                    raise Exception("实体数量太少，跳过GPU优化")

                vector_dim = len(entity_vectors[valid_entities[0]])
                gpu_vectors = cp.zeros((len(valid_entities), vector_dim), dtype=cp.float32)

                for i, entity in enumerate(valid_entities):
                    vec = entity_vectors[entity]
                    if hasattr(vec, 'device'):  
                        gpu_vectors[i] = cp.asarray(vec)
                    else:  
                        gpu_vectors[i] = cp.array(vec, dtype=cp.float32)

                print(f"    🚀 GPU计算中... 矩阵大小: {len(valid_entities)}x{len(valid_entities)}")

                try:
                    gpu_util = cp.cuda.runtime.memGetInfo()
                    free_mem, total_mem = gpu_util
                    used_mem = total_mem - free_mem
                    util_percent = (used_mem / total_mem) * 100
                    print(f"    📊 GPU内存使用: {used_mem/1024**3:.1f}GB/{total_mem/1024**3:.1f}GB ({util_percent:.1f}%)")
                except:
                    pass

                norms = cp.linalg.norm(gpu_vectors, axis=1, keepdims=True)
                norms = cp.where(norms == 0, 1.0, norms)  
                normalized_vectors = gpu_vectors / norms

                similarity_matrix = cp.dot(normalized_vectors, normalized_vectors.T)

                block_size = min(1000, len(valid_entities))  

                for i in range(0, len(valid_entities), block_size):
                    block_end = min(i + block_size, len(valid_entities))
                    block_similarities = similarity_matrix[i:block_end].get()  

                    for local_idx, global_i in enumerate(range(i, block_end)):
                        entity1 = valid_entities[global_i]
                        similarities['entity_similarities'][entity1] = {}

                        for j, entity2 in enumerate(valid_entities):
                            if global_i != j:
                                similarity = float(block_similarities[local_idx, j])
                                if similarity > similarity_threshold:
                                    similarities['entity_similarities'][entity1][entity2] = similarity
                                    total_entity_pairs += 1

                del gpu_vectors, normalized_vectors, similarity_matrix

                print(f"    ✅ GPU计算完成: {total_entity_pairs} 对相似实体关系")

            except Exception as e:
                print(f"    ⚠️ GPU优化失败，使用CPU模式: {e}")
                self._calculate_entity_similarities_cpu_fallback(
                    valid_entities, entity_vectors, similarities, similarity_threshold, total_entity_pairs
                )

            except ImportError:
                print("    ⚠️ CuPy不可用，使用CPU模式计算")
                vectors_list = []
                for entity in valid_entities:
                    vec = entity_vectors[entity]
                    if hasattr(vec, 'get'):
                        vec = vec.get()
                    vectors_list.append(vec)
                vectors = np.array(vectors_list)

                with tqdm(total=len(valid_entities), desc=f"    [{entity_type}] 实体相似度", ncols=80) as pbar:
                    for i in range(0, len(valid_entities), batch_size):
                        batch_end = min(i + batch_size, len(valid_entities))
                        batch_entities = valid_entities[i:batch_end]
                        batch_vectors = vectors[i:batch_end]

                        dot_product = np.dot(batch_vectors, vectors.T)
                        batch_norms = np.linalg.norm(batch_vectors, axis=1, keepdims=True)
                        all_norms = np.linalg.norm(vectors, axis=1, keepdims=True).T
                        similarity_matrix = dot_product / (batch_norms * all_norms)

                        for batch_idx, entity1 in enumerate(batch_entities):
                            global_idx = i + batch_idx
                            similarities['entity_similarities'][entity1] = {}

                            for j, entity2 in enumerate(valid_entities):
                                if entity1 != entity2:
                                    similarity = float(similarity_matrix[batch_idx, j])
                                    if similarity > similarity_threshold:
                                        similarities['entity_similarities'][entity1][entity2] = similarity
                                        total_entity_pairs += 1

                        pbar.update(len(batch_entities))

            except Exception as e:
                print(f"    ⚠️ GPU计算失败，使用CPU模式: {e}")
                vectors_list = []
                for entity in valid_entities:
                    vec = entity_vectors[entity]
                    if hasattr(vec, 'get'):
                        vec = vec.get()
                    vectors_list.append(vec)
                vectors = np.array(vectors_list)

                with tqdm(total=len(valid_entities), desc=f"    [{entity_type}] 实体相似度", ncols=80) as pbar:
                    for i in range(0, len(valid_entities), batch_size):
                        batch_end = min(i + batch_size, len(valid_entities))
                        batch_entities = valid_entities[i:batch_end]
                        batch_vectors = vectors[i:batch_end]

                        dot_product = np.dot(batch_vectors, vectors.T)
                        batch_norms = np.linalg.norm(batch_vectors, axis=1, keepdims=True)
                        all_norms = np.linalg.norm(vectors, axis=1, keepdims=True).T
                        similarity_matrix = dot_product / (batch_norms * all_norms)

                        for batch_idx, entity1 in enumerate(batch_entities):
                            global_idx = i + batch_idx
                            similarities['entity_similarities'][entity1] = {}

                            for j, entity2 in enumerate(valid_entities):
                                if entity1 != entity2:
                                    similarity = float(similarity_matrix[batch_idx, j])
                                    if similarity > similarity_threshold:
                                        similarities['entity_similarities'][entity1][entity2] = similarity
                                        total_entity_pairs += 1

                        pbar.update(len(batch_entities))

        print(f"✅ 实体相似度计算完成，总共 {total_entity_pairs} 对相似实体关系")

        print("🚀 快速计算属性相似度...")

        attribute_types = set()
        for entity_attrs in self.attribute_library.values():
            attribute_types.update(entity_attrs.keys())

        total_attr_pairs = 0

        for attr_type in attribute_types:
            all_values = set()
            for entity_attrs in self.attribute_library.values():
                if attr_type in entity_attrs:
                    if isinstance(entity_attrs[attr_type], list):
                        all_values.update(entity_attrs[attr_type])
                    else:
                        all_values.add(entity_attrs[attr_type])

            unique_values = list(all_values)
            if len(unique_values) < 2:
                continue
            if attr_type == 'relations':
                value_vectors = {}
                valid_values = []

                for value in unique_values:
                    doc = self.nlp(value)
                    if doc and doc.has_vector:
                        value_vectors[value] = doc.vector
                        valid_values.append(value)

                if len(valid_values) >= 2:
                    vectors = np.array([value_vectors[value].get() if hasattr(value_vectors[value], 'get') else value_vectors[value] for value in valid_values])

                    for i in range(0, len(valid_values), batch_size):
                        batch_end = min(i + batch_size, len(valid_values))
                        batch_values = valid_values[i:batch_end]
                        batch_vectors = np.array([value_vectors[value].get() if hasattr(value_vectors[value], 'get') else value_vectors[value] for value in batch_values])

                        dot_product = np.dot(batch_vectors, vectors.T)
                        batch_norms = np.linalg.norm(batch_vectors, axis=1, keepdims=True)
                        all_norms = np.linalg.norm(vectors, axis=1, keepdims=True).T
                        similarity_matrix = dot_product / (batch_norms * all_norms)

                        for batch_idx, value1 in enumerate(batch_values):
                            similarities['attribute_similarities'][attr_type][value1] = {}
                            for j, value2 in enumerate(valid_values):
                                if value1 != value2:
                                    similarity = float(similarity_matrix[batch_idx, j])
                                    if similarity > similarity_threshold:
                                        similarities['attribute_similarities'][attr_type][value1][value2] = similarity
                                        total_attr_pairs += 1

            elif attr_type == 'year':
                years = []
                for value in unique_values:
                    try:
                        years.append((value, int(value)))
                    except ValueError:
                        continue

                for i, (year1_str, year1) in enumerate(years):
                    similarities['attribute_similarities'][attr_type][year1_str] = {}
                    for j, (year2_str, year2) in enumerate(years):
                        if i != j:
                            year_diff = abs(year1 - year2)
                            similarity = 1.0 / (1.0 + year_diff / 10.0)
                            if similarity > similarity_threshold:
                                similarities['attribute_similarities'][attr_type][year1_str][year2_str] = similarity
                                total_attr_pairs += 1

            else:
                for i, value1 in enumerate(unique_values):
                    similarities['attribute_similarities'][attr_type][value1] = {}
                    for j, value2 in enumerate(unique_values):
                        if i != j:
                            similarity = self._calculate_semantic_similarity(str(value1), str(value2))
                            if similarity > similarity_threshold:
                                similarities['attribute_similarities'][attr_type][value1][value2] = similarity
                                total_attr_pairs += 1

        print(f"✅ 属性相似度计算完成，总共 {total_attr_pairs} 对相似属性关系")

        for entity in similarities['entity_similarities']:
            sorted_similarities = sorted(
                similarities['entity_similarities'][entity].items(),
                key=lambda x: x[1],
                reverse=True
            )
            similarities['entity_similarities'][entity] = dict(sorted_similarities)

        for attr_type in similarities['attribute_similarities']:
            for attr_value in similarities['attribute_similarities'][attr_type]:
                sorted_similarities = sorted(
                    similarities['attribute_similarities'][attr_type][attr_value].items(),
                    key=lambda x: x[1],
                    reverse=True
                )
                similarities['attribute_similarities'][attr_type][attr_value] = dict(sorted_similarities)

        similarities['attribute_similarities'] = dict(similarities['attribute_similarities'])
        self.similarity_cache['entity_similarities'] = similarities['entity_similarities']
        self.similarity_cache['attribute_similarities'] = similarities['attribute_similarities']
    
    def get_entity_library_stats(self) -> Dict[str, int]:
        stats = {}
        for entity_type, entities in self.replacement_library.items():
            stats[entity_type] = len(entities)
        return stats
    
    def get_similarity_cache_stats(self) -> Dict[str, Dict]:
        stats = {
            'entity_similarities': {
                'total_entities': len(self.similarity_cache['entity_similarities']),
                'total_similarity_pairs': sum(len(sim_dict) for sim_dict in self.similarity_cache['entity_similarities'].values())
            },
            'attribute_similarities': {
                'total_attr_types': len(self.similarity_cache['attribute_similarities']),
                'total_attr_values': sum(len(attr_dict) for attr_dict in self.similarity_cache['attribute_similarities'].values()),
                'total_similarity_pairs': sum(
                    len(attr_dict[attr_value]) for attr_dict in self.similarity_cache['attribute_similarities'].values()
                    for attr_value in attr_dict
                )
            }
        }
        return stats

    def load_similarity_cache_from_file(self, file_path: str) -> bool:
        try:
            import json
            with open(file_path, 'r', encoding='utf-8') as f:
                loaded_cache = json.load(f)

            if 'entity_similarities' not in loaded_cache or 'attribute_similarities' not in loaded_cache:
                print(f"❌ 相似度缓存文件格式错误: {file_path}")
                return False

            self.similarity_cache = loaded_cache
            return True

        except FileNotFoundError:
            print(f"❌ 相似度缓存文件不存在: {file_path}")
            return False
        except json.JSONDecodeError as e:
            print(f"❌ 相似度缓存文件JSON解析错误: {e}")
            return False
        except Exception as e:
            print(f"❌ 加载相似度缓存时出错: {e}")
            return False

@dataclass
class ReasoningPath:
    entities: List[str]  
    relations: List[str]  
    attributes: List[Dict[str, str]] 

@dataclass
class CounterfactualResult:
    original_context: str
    counterfactual_context: str
    original_question: str
    counterfactual_question: str
    original_answer: str
    counterfactual_answer: str
    key_entity: str
    replacement_entity: str
    modified_attributes: List[Tuple[str, str, str]]  
    reasoning_path: ReasoningPath
    distance_score: float  

class CounterfactualGenerator:
    
    def __init__(self):
        self._setup_spacy()

        self.spacy_entity_mapping = {
            'PERSON': 'person',
            'ORG': 'organization',
            'GPE': 'location',
            'LOC': 'location',
            'WORK_OF_ART': 'work',
            'PRODUCT': 'work',
            'DATE': 'temporal',
            'TIME': 'temporal',
            'MONEY': 'temporal',
            'PERCENT': 'concept',
            'NORP': 'organization',
            'FACILITY': 'location',
            'EVENT': 'concept',
            'LANGUAGE': 'concept'
        }

        self.replacement_library = defaultdict(list)
        self.attribute_library = defaultdict(dict)

        self.similarity_cache = {
            'entity_similarities': {},      
            'attribute_similarities': {}    
        }

    def _setup_spacy(self):
        spacy.require_cpu()
        self.nlp = spacy.load("en_core_web_lg")

    def _calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        doc1 = self.nlp(text1)
        doc2 = self.nlp(text2)

        if doc1 and doc2 and doc1.has_vector and doc2.has_vector:
            similarity = doc1.similarity(doc2)
            return float(similarity)

        return 0.0

    def _extract_entities_with_spacy(self, text: str) -> List[Tuple[str, str, str]]:
        if not self.nlp:
            return []

        doc = self.nlp(text)
        entities = []

        for ent in doc.ents:
            custom_type = self.spacy_entity_mapping.get(ent.label_, 'concept')
            entities.append((ent.text, custom_type, ent.label_))

        return entities

    @staticmethod
    def chunk_data(data: List, chunk_size: int) -> List[List]:
        return [data[i:i + chunk_size] for i in range(0, len(data), chunk_size)]

    @staticmethod
    def _extract_attributes_worker(chunk_data: List[Dict], entity: str,
                                 attribute_library: Dict, nlp):
        for result in chunk_data:
            context = result.get('context', [])
            for paragraph in context:
                if len(paragraph) >= 2:
                    sentences = paragraph[1] if isinstance(paragraph[1], list) else [paragraph[1]]
                    for sentence in sentences:
                        if isinstance(sentence, str) and entity in sentence:
                            doc = nlp(sentence)

                            import re
                            years = re.findall(r'\b(19|20)\d{2}\b', sentence)
                            for year in years:
                                if entity not in attribute_library:
                                    attribute_library[entity] = {}
                                if 'year' not in attribute_library[entity]:
                                    attribute_library[entity]['year'] = []
                                if year not in attribute_library[entity]['year']:
                                    attribute_library[entity]['year'].append(year)

                            verbs = []
                            for token in doc:
                                if token.pos_ == 'VERB' and token.dep_ not in ['aux', 'auxpass']:
                                    verb_lemma = token.lemma_.lower()
                                    verbs.append(verb_lemma)

                            for verb in verbs:
                                if entity not in attribute_library:
                                    attribute_library[entity] = {}
                                if 'relations' not in attribute_library[entity]:
                                    attribute_library[entity]['relations'] = []
                                if verb not in attribute_library[entity]['relations']:
                                    attribute_library[entity]['relations'].append(verb)

    def classify_entity_type(self, entity: str) -> Optional[str]:
        doc = self.nlp(entity)
        for ent in doc.ents:
            if ent.text == entity:
                return self.spacy_entity_mapping.get(ent.label_, 'concept')
        return None
    
    def find_replacement_entity(self, entity: str, entity_type: str) -> Optional[str]:
        if entity_type not in self.replacement_library:
            return None

        candidates = [e for e in self.replacement_library[entity_type] if e != entity]
        if not candidates:
            return self._generate_entity_variant(entity, entity_type)

        if entity in self.similarity_cache['entity_similarities']:
            cached_similarities = self.similarity_cache['entity_similarities'][entity]
            valid_candidates = sorted(cached_similarities.items(), key=lambda x: x[1], reverse=True)[:10]
            filtered_candidates = [cand for cand, sim in valid_candidates if cand != entity]

            if filtered_candidates:
                return random.choice(filtered_candidates)

        return random.choice(candidates)
    
    def _generate_entity_variant(self, entity: str, entity_type: str) -> str:
        return f"{entity_type.title()}_{entity}"
    
    def _smart_replace_relation(self, context: str, old_relation: str, new_relation: str) -> str:
        doc = self.nlp(context)

        old_forms = set()
        new_forms = set()

        old_doc = self.nlp(old_relation)
        if old_doc:
            old_forms.add(old_relation.lower())
            old_forms.add(old_doc[0].lemma_.lower())  

        new_doc = self.nlp(new_relation)
        if new_doc:
            new_forms.add(new_relation.lower())
            new_forms.add(new_doc[0].lemma_.lower()) 

        modified_context = context
        for old_form in old_forms:
            if old_form in modified_context.lower():
                import re
                pattern = re.compile(re.escape(old_form), re.IGNORECASE)
                modified_context = pattern.sub(new_relation, modified_context)

        return modified_context
    
    def calculate_distance_score(self, original_context, counterfactual_context,
                               original_question: str, counterfactual_question: str) -> float:
        if isinstance(original_context, list):
            original_context_str = self.build_context_string(original_context)
        else:
            original_context_str = original_context

        if isinstance(counterfactual_context, list):
            counterfactual_context_str = self.build_context_string(counterfactual_context)
        else:
            counterfactual_context_str = counterfactual_context

        context_distance = self._calculate_semantic_distance(original_context_str, counterfactual_context_str)
        question_distance = self._calculate_semantic_distance(original_question, counterfactual_question)

        lambda_weight = 0.3  
        distance_score = lambda_weight * (question_distance ** 2) + context_distance

        return distance_score

    def _calculate_semantic_distance(self, text1: str, text2: str) -> float:
        if not text1 and not text2:
            return 0.0
        if not text1 or not text2:
            return 1.0

        similarity = self._calculate_semantic_similarity(text1, text2)

        distance = 1.0 - similarity

        return distance

    def build_context_string(self, context: List) -> str:
        if not context:
            return ""

        context_parts = []

        for item in context:
            if len(item) >= 2:
                title = item[0]
                paragraphs = item[1]

                context_parts.append(f"[{title}]")

                if isinstance(paragraphs, list):
                    for paragraph in paragraphs:
                        if paragraph.strip():
                            context_parts.append(paragraph)
                else:
                    if paragraphs and paragraphs.strip():
                        context_parts.append(paragraphs)

                context_parts.append("")  

        return "\n".join(context_parts).strip()

    def _replace_entity_in_structured_context(self, context: List, old_entity: str, new_entity: str) -> List:

        new_context = []

        for item in context:
            if len(item) >= 2:
                title = item[0]
                paragraphs = item[1]

                new_title = title.replace(old_entity, new_entity)

                new_paragraphs = []
                if isinstance(paragraphs, list):
                    for paragraph in paragraphs:
                        new_paragraph = paragraph.replace(old_entity, new_entity)
                        new_paragraphs.append(new_paragraph)
                else:
                    new_paragraphs = paragraphs.replace(old_entity, new_entity)

                new_context.append([new_title, new_paragraphs])

        return new_context

    def _replace_attribute_from_cache(self, text: str, old_attr: str, attr_type: str) -> Optional[Tuple[str, str]]:
        cache = self.similarity_cache.get('attribute_similarities', {})
        if attr_type not in cache or old_attr not in cache[attr_type]:
            return None

        sim_dict = cache[attr_type][old_attr]
        sim_list = [(attr, sim) for attr, sim in sim_dict.items() if attr != old_attr]
        sim_list.sort(key=lambda x: x[1], reverse=True)
        top_attrs = [attr for attr, _ in sim_list[:1]]

        if not top_attrs:
            return None

        new_attr = random.choice(top_attrs)

        if attr_type == 'year':
            try:
                if not (1900 <= int(new_attr) <= 2023):
                    return None
            except ValueError:
                return None

        if attr_type == 'relations':
            replaced_text = self._smart_replace_relation_in_text(text, old_attr, new_attr)
        else:
            replaced_text = text.replace(old_attr, new_attr)

        if replaced_text == text and attr_type == 'relations':
            replaced_text = text.replace(old_attr, new_attr)

        return (replaced_text, new_attr)

    def modify_attributes_structured(self, entity: str, replacement_entity: str, context: List) -> Tuple[List, List[Tuple[str, str, str]]]:
        modified_context = [item[:] for item in context]  
        modified_attributes = []

        if entity in self.attribute_library:
            entity_attrs = self.attribute_library[entity]
            cache = self.similarity_cache.get('attribute_similarities', {})

            for i, item in enumerate(modified_context):
                if len(item) >= 2:
                    title = item[0]
                    paragraphs = item[1]

                    if entity in title:
                        modified_context[i][0], title_attrs = self._modify_attributes_in_text(
                            title, entity, entity_attrs, cache
                        )
                        modified_attributes.extend(title_attrs)

                    if isinstance(paragraphs, list):
                        for j, paragraph in enumerate(paragraphs):
                            if entity in paragraph:
                                modified_paragraph, para_attrs = self._modify_attributes_in_text(
                                    paragraph, entity, entity_attrs, cache
                                )
                                modified_context[i][1][j] = modified_paragraph
                                modified_attributes.extend(para_attrs)
                    else:
                        if isinstance(paragraphs, str) and entity in paragraphs:
                            modified_paragraph, para_attrs = self._modify_attributes_in_text(
                                paragraphs, entity, entity_attrs, cache
                            )
                            modified_context[i][1] = modified_paragraph
                            modified_attributes.extend(para_attrs)

        return modified_context, modified_attributes

    def _modify_attributes_in_text(self, text: str, entity: str, entity_attrs: Dict,
                                  cache: Dict) -> Tuple[str, List[Tuple[str, str, str]]]:
        modified_text = text
        modified_attributes = []

        for attr_type, attr_values in entity_attrs.items():
            if attr_type not in cache:
                continue

            for old_attr in attr_values:
                if self._attribute_in_text_flexible(text, old_attr, attr_type):
                    result = self._replace_attribute_from_cache(text, old_attr, attr_type)
                    if result is not None:
                        replaced_text, new_attr = result
                        modified_text = replaced_text
                        modified_attributes.append((entity, old_attr, new_attr))
                        break

        return modified_text, modified_attributes

    def _attribute_in_text_flexible(self, text: str, attr: str, attr_type: str) -> bool:
        text_lower = text.lower()

        if attr_type == 'year':
            return attr in text
        elif attr_type == 'relations':
            if not self.nlp:
                return attr.lower() in text_lower

            doc = self.nlp(text)
            attr_lower = attr.lower()

            for token in doc:
                if token.lemma_.lower() == attr_lower:
                    return True
                if token.text.lower() == attr_lower:
                    return True

            return False
        else:
            return attr.lower() in text_lower

    def _smart_replace_relation_in_text(self, text: str, old_relation: str, new_relation: str) -> str:
        if not self.nlp:
            return text.replace(old_relation, new_relation)

        doc = self.nlp(text)

        old_forms = set()
        new_forms = set()

        old_doc = self.nlp(old_relation)
        if old_doc:
            old_forms.add(old_relation.lower())
            old_forms.add(old_doc[0].lemma_.lower()) 

        new_doc = self.nlp(new_relation)
        if new_doc:
            new_forms.add(new_relation.lower())
            new_forms.add(new_doc[0].lemma_.lower())  

        modified_text = text
        for old_form in old_forms:
            if old_form in modified_text.lower():
                import re
                pattern = re.compile(re.escape(old_form), re.IGNORECASE)
                modified_text = pattern.sub(new_relation, modified_text)

        return modified_text

    def generate_counterfactual(self, sample: Dict) -> Optional[CounterfactualResult]:
        question = sample.get('question', '')
        answer = sample.get('answer', '')
        context = sample.get('context', [])

        key_entities = GraphBasedCounterfactualGenerator._extract_key_entities_worker(sample.get('analysis_result', {}))
        best_result = self._optimize_counterfactual_generation(
            question, answer, context, key_entities
        )

        return best_result

    def _optimize_counterfactual_generation(self, question: str, answer: str,
                                          context: List, key_entities: List[str],
                                          max_iterations: int = 5) -> Optional[CounterfactualResult]:
        if not key_entities:
            return None

        best_result = None
        best_score = float('-inf')  

        for iteration in range(max_iterations):
            selected_entities = key_entities[:1]

            candidate_result = self._generate_candidate_counterfactual_structured(
                question, answer, context, selected_entities
            )

            if candidate_result:
                score = self._evaluate_counterfactual_quality_structured(
                    context, candidate_result.counterfactual_context, question, candidate_result.counterfactual_question
                )

                if score > best_score:
                    best_score = score
                    best_result = candidate_result

        return best_result

    def _generate_candidate_counterfactual_structured(self, question: str, answer: str,
                                                     original_context: List, entities_to_replace: List[str]
                                                     ) -> Optional[CounterfactualResult]:
        counterfactual_context = [item[:] for item in original_context]  
        modified_attributes = []
        replaced_entities = []

        for entity in entities_to_replace:
            entity_type = self.classify_entity_type(entity)
            if not entity_type:
                continue

            replacement_entity = self.find_replacement_entity(entity, entity_type)
            if not replacement_entity:
                replacement_entity = self._generate_entity_variant(entity, entity_type)

            counterfactual_context = self._replace_entity_in_structured_context(
                counterfactual_context, entity, replacement_entity
            )

            counterfactual_context, new_attributes = self.modify_attributes_structured(
                entity, replacement_entity, counterfactual_context
            )
            modified_attributes.extend(new_attributes)
            replaced_entities.append((entity, replacement_entity))

        if not replaced_entities:
            return None

        counterfactual_question = question
        for old_entity, new_entity in replaced_entities:
            counterfactual_question = counterfactual_question.replace(old_entity, new_entity)

        counterfactual_answer = answer
        for old_entity, new_entity in replaced_entities:
            counterfactual_answer = counterfactual_answer.replace(old_entity, new_entity)

        reasoning_path = ReasoningPath(
            entities=[old for old, _ in replaced_entities] + [new for _, new in replaced_entities],
            relations=[],
            attributes=[{attr[1]: attr[2]} for attr in modified_attributes]
        )

        distance_score = self.calculate_distance_score(
            original_context, counterfactual_context, question, counterfactual_question
        )

        return CounterfactualResult(
            original_context=original_context,
            counterfactual_context=counterfactual_context,
            original_question=question,
            counterfactual_question=counterfactual_question,
            original_answer=answer,
            counterfactual_answer=counterfactual_answer,
            key_entity=[old for old, _ in replaced_entities],  
            replacement_entity=[new for _, new in replaced_entities],  
            modified_attributes=modified_attributes,
            reasoning_path=reasoning_path,
            distance_score=distance_score
        )

    def _evaluate_counterfactual_quality_structured(self, original_context: List,
                                                  counterfactual_context: List,
                                                  original_question: str,
                                                  counterfactual_question: str) -> float:
        original_context_str = self.build_context_string(original_context)
        counterfactual_context_str = self.build_context_string(counterfactual_context)

        context_distance = self._calculate_semantic_distance(
            original_context_str, counterfactual_context_str
        )
        question_distance = self._calculate_semantic_distance(
            original_question, counterfactual_question
        )

        context_weight = 0.3    
        question_weight = 0.7   

        quality_score = (context_weight * context_distance -
                        question_weight * question_distance)

        return quality_score

def _process_sample_worker(sample_data: Tuple[Dict, Dict, Dict, Dict]) -> Optional[Dict]:
    sample, replacement_library, attribute_library, similarity_cache = sample_data

    try:
        sub_generator = CounterfactualGenerator()

        sub_generator.replacement_library = replacement_library
        sub_generator.attribute_library = attribute_library
        sub_generator.similarity_cache = similarity_cache
    except Exception as e:
        print(f"❌ Worker进程初始化失败: {e}")
        return None

    try:
        counterfactual = sub_generator.generate_counterfactual(sample)
    except Exception as e:
        print(f"❌ 生成反事实时出错: {e}, sample类型: {type(sample)}")
        return None

    if counterfactual:
        result = {
            **sample,
            'counterfactual': {
                'counterfactual_context': counterfactual.counterfactual_context,
                'counterfactual_question': counterfactual.counterfactual_question,
                'counterfactual_answer': counterfactual.counterfactual_answer,
                'key_entity': counterfactual.key_entity,
                'replacement_entity': counterfactual.replacement_entity,
                'modified_attributes': counterfactual.modified_attributes,
                'distance_score': counterfactual.distance_score
            }
        }
        return result
    return None

def process_dataset_multiprocess(analysis_results: List[Dict],
                                    replacement_library: Dict,
                                    attribute_library: Dict,
                                    similarity_cache: Dict,
                                    max_samples: Optional[int] = None,
                                    num_processes: Optional[int] = None) -> List[Dict]:
    if max_samples and max_samples > 0:
        analysis_results = analysis_results[:max_samples]

    if not analysis_results:
        return []

    if num_processes is None:
        num_processes = min(multiprocessing.cpu_count(), len(analysis_results))

    print(f"🚀 使用 {num_processes} 个进程进行并行生成反事实")

    sample_data_list = []
    for sample in analysis_results:
        sample_data_list.append((
            sample,
            replacement_library,
            attribute_library,
            similarity_cache
        ))

    results = []

    from tqdm import tqdm  
    import multiprocessing as mp

    failed_count = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=num_processes, maxtasksperchild=1) as pool:
        for result in tqdm(
            pool.imap_unordered(_process_sample_worker, sample_data_list), total=len(sample_data_list), desc="处理进度"
        ):
            if result is not None:
                results.append(result)
            else:
                failed_count += 1

    if failed_count > 0:
        print(f"⚠️ 总共 {failed_count} 个样本处理失败")

    results.sort(key=lambda x: analysis_results.index(x) if 'original_index' in x else 0)

    return results

def main():
    global generator  
    entity_library_file = "/root/autodl-tmp/CQG/pyGAT/output/entity_library.json"
    
    import os
    if os.path.exists(entity_library_file):
        generator = GraphBasedCounterfactualGenerator(use_gpu=True)  
        print("📁 检测到已保存的实体知识库文件，正在加载...")
        if generator.load_entity_library_from_file(entity_library_file):
            print("✅ 实体知识库加载完成，跳过构建过程")
    else:
        analysis_results=[]
        for dataset_name in ["train","dev","test"]:
            with open(f"/root/autodl-tmp/CQG/pyGAT/output/context_gat_{dataset_name}_results.json", 'r', encoding='utf-8') as f:
                t_analysis_results = json.load(f)
                analysis_results.extend(t_analysis_results)

        analysis_results = analysis_results[:]
        print(f"加载了 {len(analysis_results)} 个分析结果")

        generator = GraphBasedCounterfactualGenerator(use_gpu=False)  
        print("📝 未找到实体知识库文件，开始构建...")
        generator.load_entity_knowledge(
            analysis_results,
            num_processes=64    
        )
        entity_library_file = "/root/autodl-tmp/CQG/pyGAT/output/entity_library.json"
        entity_data = {
            'replacement_library': dict(generator.replacement_library),
            'attribute_library': dict(generator.attribute_library)
        }
        with open(entity_library_file, 'w', encoding='utf-8') as f:
            json.dump(entity_data, f, ensure_ascii=False, indent=2)
        print(f"实体知识库已保存到: {entity_library_file}")
    print(f"实体替换库统计: {generator.get_entity_library_stats()}")

    similarity_cache_file = "/root/autodl-tmp/CQG/pyGAT/output/similarity_cache.json"
    if os.path.exists(similarity_cache_file):
        print("📁 检测到已保存的相似度缓存文件，正在加载...")
        if generator.load_similarity_cache_from_file(similarity_cache_file):
            print("✅ 相似度缓存加载完成，跳过计算过程")
    else:
        print("📝 未找到相似度缓存文件，开始计算...")
        generator.calculate_all_similarities_fast(
            batch_size=1000,       
            similarity_threshold=0.5  
        )
        print(f"相似度统计: {generator.get_similarity_cache_stats()}")

        with open(similarity_cache_file, 'w', encoding='utf-8') as f:
            json.dump(generator.similarity_cache, f, ensure_ascii=False, indent=2)
        print(f"相似度缓存已保存到: {similarity_cache_file}")
    
    with open("/root/autodl-tmp/CQG/pyGAT/output/context_gat_dev_results.json", 'r', encoding='utf-8') as f:
        analysis_results = json.load(f) 
    analysis_results = analysis_results[:]
    print(f"加载了 {len(analysis_results)} 个分析结果")

    print("="*50)
    print("🔄 开始生成反事实样本...")
    results = process_dataset_multiprocess(
        analysis_results,
        generator.replacement_library,
        generator.attribute_library,
        generator.similarity_cache,
        max_samples=-1,
        num_processes=64
        )

    output_file = "/root/autodl-tmp/CQG/pyGAT/output/counterfactual_dev_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"结果已保存到: {output_file}")
    print(f"总样本数: {len(results)}")
    
if __name__ == "__main__":
    main()
