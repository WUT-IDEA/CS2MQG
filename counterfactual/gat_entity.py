import json
import torch
import torch.nn.functional as F
import numpy as np
import networkx as nx
from collections import defaultdict, Counter
import os
from tqdm import tqdm
import multiprocessing as mp
from multiprocessing import Pool, Manager
import time
from functools import partial
import argparse

from models import GAT

from entity_extractor import EntityExtractor

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

class SingleContextGraphBuilder:
    def __init__(self):
        self.entity_extractor = EntityExtractor(use_spacy=True)
        
    def build_graph_from_single_context(self, context_item):
        context = context_item.get('context', [])
        
        all_entities = set()
        paragraph_entities = {}  

        for i, paragraph in enumerate(context):
            if len(paragraph) >= 2:
                sentences = paragraph[1] if isinstance(paragraph[1], list) else [paragraph[1]]

                paragraph_entities_list = []

                for sentence in sentences:
                    if isinstance(sentence, str):
                        entities = self.entity_extractor.extract_entities_spacy(sentence)
                        paragraph_entities_list.extend(entities)

                paragraph_entities[f'paragraph_{i}'] = paragraph_entities_list
                all_entities.update(paragraph_entities_list)
        
        filtered_entities = []
        for entity in all_entities:
            if (len(entity) > 2 and 
                not entity.isdigit() and 
                len(entity.split()) <= 4):  
                filtered_entities.append(entity)
        
        if len(filtered_entities) < 2:
            return None, None, None, None
        
        entity_to_idx = {entity: idx for idx, entity in enumerate(filtered_entities)}
        idx_to_entity = {idx: entity for entity, idx in entity_to_idx.items()}
        
        edges = []
        edge_weights = defaultdict(int)
        
        for para_name, para_entities in paragraph_entities.items():
            para_entities = [e for e in para_entities if e in entity_to_idx]
            for i, entity1 in enumerate(para_entities):
                for entity2 in para_entities[i+1:]:
                    if entity1 != entity2:
                        idx1, idx2 = entity_to_idx[entity1], entity_to_idx[entity2]
                        edge_weights[(min(idx1, idx2), max(idx1, idx2))] += 1

        for (idx1, idx2), weight in edge_weights.items():
            edges.append([idx1, idx2])
        
        num_nodes = len(filtered_entities)
        adj = np.zeros((num_nodes, num_nodes))
        for idx1, idx2 in edges:
            adj[idx1, idx2] = 1
            adj[idx2, idx1] = 1  
        
        features = np.zeros((num_nodes, 4))  
        for entity, idx in entity_to_idx.items():
            features[idx, 0] = len(entity)  
            features[idx, 1] = len(entity.split())  
            features[idx, 2] = 1 if entity in paragraph_entities.get('paragraph_0', []) else 0  
            features[idx, 3] = sum(1 for para_entities in paragraph_entities.values()
                                 if entity in para_entities)  
        
        return adj, features, entity_to_idx, idx_to_entity

class SingleContextGATAnalyzer:
    def __init__(self, nfeat=4, nhid=8, nclass=2, dropout=0.5, alpha=0.2, nheads=4):
        self.nfeat = nfeat
        self.nhid = nhid
        self.nclass = nclass
        self.dropout = dropout
        self.alpha = alpha
        self.nheads = nheads
        self.graph_builder = SingleContextGraphBuilder()
    
    def analyze_single_context(self, context_item):
        adj, features, entity_to_idx, idx_to_entity = self.graph_builder.build_graph_from_single_context(context_item)
        
        if adj is None:
            return None
        
        num_nodes = adj.shape[0]
        if num_nodes < 3:  
            return None
        
        adj_tensor = torch.FloatTensor(adj)
        features_tensor = torch.FloatTensor(features)
        labels_tensor = torch.LongTensor(np.random.randint(0, self.nclass, num_nodes))  
        
        model = GAT(nfeat=self.nfeat, nhid=self.nhid, nclass=self.nclass, 
                   dropout=self.dropout, alpha=self.alpha, nheads=self.nheads)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        model.train()
        
        for epoch in range(20):  
            optimizer.zero_grad()
            output = model(features_tensor, adj_tensor)
            loss = F.nll_loss(output, labels_tensor)
            loss.backward()
            optimizer.step()
        
        model.eval()
        with torch.no_grad():
            x = F.dropout(features_tensor, self.dropout, training=False)
            x = torch.cat([att(x, adj_tensor) for att in model.attentions], dim=1)
        
        G = nx.from_numpy_array(adj)
        
        centrality_metrics = {
            'degree': dict(G.degree()),
            'degree_centrality': nx.degree_centrality(G),
            'betweenness_centrality': nx.betweenness_centrality(G),
            'closeness_centrality': nx.closeness_centrality(G),
        }
        
        try:
            centrality_metrics['eigenvector_centrality'] = nx.eigenvector_centrality(G, max_iter=1000)
        except:
            centrality_metrics['eigenvector_centrality'] = centrality_metrics['degree_centrality']
        
        central_nodes = {}
        for metric_name, metric_values in centrality_metrics.items():
            sorted_nodes = sorted(metric_values.items(), key=lambda x: x[1], reverse=True)
            central_nodes[metric_name] = sorted_nodes[:min(5, len(sorted_nodes))]  
        
        return {
            'graph_stats': {
                'num_nodes': num_nodes,
                'num_edges': int(adj.sum() / 2),
                'entities': list(entity_to_idx.keys())
            },
            'central_nodes': {
                metric: [(idx_to_entity[idx], score) for idx, score in nodes]
                for metric, nodes in central_nodes.items()
            },
        }
    
    def analyze_contexts(self, data, max_samples=None):
        if max_samples:
            data = data[:max_samples]

        print(f"开始分析 {len(data)} 个样本的context...")

        results = []
        successful_analyses = 0

        with tqdm(total=len(data), desc="处理样本", unit="个") as pbar:
            for i, item in enumerate(data):
                try:
                    result = self.analyze_single_context(item)
                    if result is not None:
                        merged_result = {
                            **item,  
                            'analysis_result': result,
                            'analysis_status': 'success'
                        }
                        results.append(merged_result)
                        successful_analyses += 1
                        pbar.set_postfix({
                            '成功': successful_analyses,
                            '总计': i + 1,
                            '成功率': f"{successful_analyses/(i+1)*100:.1f}%"
                        })
                    else:
                        failed_result = {
                            **item,  
                            'analysis_result': None,
                            'analysis_status': 'failed_entity_extraction'
                        }
                        results.append(failed_result)
                        pbar.set_postfix({
                            '成功': successful_analyses,
                            '总计': i + 1,
                            '跳过': i + 1 - successful_analyses,
                            '成功率': f"{successful_analyses/(i+1)*100:.1f}%" if i > 0 else "0.0%"
                        })
                except Exception as e:
                    error_result = {
                        **item,  
                        'analysis_result': None,
                        'analysis_status': 'error',
                        'error_message': str(e)
                    }
                    results.append(error_result)

                pbar.update(1)
                pbar.set_postfix({
                    '成功': successful_analyses,
                    '总计': i + 1,
                    '成功率': f"{successful_analyses/(i+1)*100:.1f}%" if i > 0 else "0.0%"
                })

        print(f"分析完成！成功分析了 {successful_analyses}/{len(data)} 个样本")
        return results

    @staticmethod
    def worker_process(data_chunk, analyzer_params, progress_queue):
        try:
            analyzer = SingleContextGATAnalyzer(**analyzer_params)

            results = []
            successful_analyses = 0

            for i, item in enumerate(data_chunk):
                try:
                    result = analyzer.analyze_single_context(item)
                    if result is not None:
                        merged_result = {
                            **item,  
                            'analysis_result': result,
                            'analysis_status': 'success'
                        }
                        results.append(merged_result)
                        successful_analyses += 1
                    else:
                        failed_result = {
                            **item,
                            'analysis_result': None,
                            'analysis_status': 'failed_entity_extraction'
                        }
                        results.append(failed_result)

                    progress_queue.put(('progress', i + 1, len(data_chunk)))

                except Exception as e:
                    error_result = {
                        **item,
                        'analysis_result': None,
                        'analysis_status': 'error',
                        'error_message': str(e)
                    }
                    results.append(error_result)
                    progress_queue.put(('progress', i + 1, len(data_chunk)))

            progress_queue.put(('completed', successful_analyses, len(data_chunk), results))
            return results

        except Exception as e:
            progress_queue.put(('error', str(e)))
            return []

    def analyze_contexts_multiprocess(self, data, max_samples=None, num_processes=None):
        if max_samples:
            data = data[:max_samples]

        print(f"开始使用多进程分析 {len(data)} 个样本的context...")

        if num_processes is None:
            num_processes = min(mp.cpu_count(), 8)  
        num_processes = min(num_processes, len(data)) 

        print(f"使用 {num_processes} 个进程进行处理")

        chunk_size = len(data) // num_processes
        chunks = []
        for i in range(num_processes):
            start_idx = i * chunk_size
            end_idx = (i + 1) * chunk_size if i < num_processes - 1 else len(data)
            chunks.append(data[start_idx:end_idx])

        print(f"数据已分割为 {len(chunks)} 个块，平均每块 {chunk_size} 个样本")

        manager = Manager()
        progress_queue = manager.Queue()

        analyzer_params = {
            'nfeat': self.nfeat,
            'nhid': self.nhid,
            'nclass': self.nclass,
            'dropout': self.dropout,
            'alpha': self.alpha,
            'nheads': self.nheads
        }

        worker_func = partial(self.worker_process, analyzer_params=analyzer_params, progress_queue=progress_queue)

        with Pool(processes=num_processes) as pool:
            async_results = [pool.apply_async(worker_func, (chunk,)) for chunk in chunks]

            completed_processes = 0
            total_progress = 0
            process_progress = [0] * num_processes
            successful_total = 0

            with tqdm(total=len(data), desc="多进程处理", unit="个") as pbar:
                while completed_processes < num_processes:
                    try:
                        message = progress_queue.get(timeout=1.0)

                        if message[0] == 'progress':
                            process_idx = total_progress // chunk_size
                            if process_idx < len(process_progress):
                                process_progress[process_idx] += 1
                            total_progress += 1
                            pbar.update(1)

                        elif message[0] == 'completed':
                            completed_processes += 1
                            successful_count = message[1]
                            total_count = message[2]
                            successful_total += successful_count

                            success_rate = successful_count / total_count * 100 if total_count > 0 else 0
                            print(f"进程 {completed_processes}/{num_processes} 完成: "
                                  f"{successful_count}/{total_count} 成功 ({success_rate:.1f}%)")

                        elif message[0] == 'error':
                            completed_processes += 1
                            print(f"进程出现错误: {message[1]}")

                    except:
                        continue

            results = []
            for async_result in async_results:
                try:
                    chunk_results = async_result.get(timeout=10)
                    results.extend(chunk_results)
                except Exception as e:
                    print(f"收集结果时出现错误: {e}")

        successful_analyses = successful_total
        print(f"\n多进程分析完成！成功分析了 {successful_analyses}/{len(data)} 个样本")
        success_rate = successful_analyses / len(data) * 100 if len(data) > 0 else 0
        print(f"总体成功率: {success_rate:.1f}%")

        return results

def main(use_multiprocess=True, num_processes=None, max_samples=-1, datasets=None):
    if use_multiprocess:
        print("开始Context GAT多进程分析...")
    else:
        print("开始Context GAT单进程分析...")

    analyzer = SingleContextGATAnalyzer(
        nfeat=4,      
        nhid=8,       
        nclass=2,     
        dropout=0.5, 
        alpha=0.2,    
        nheads=4     
    )

    output_dir = "/root/autodl-tmp/CQG/pyGAT/output"
    os.makedirs(output_dir, exist_ok=True)

    all_datasets = {
        'train': "/root/autodl-tmp/CQG/pyGAT/hotpot/train.json",
        'dev': "/root/autodl-tmp/CQG/pyGAT/hotpot/dev.json",
        'test': "/root/autodl-tmp/CQG/pyGAT/hotpot/test.json"
    }

    if datasets is None:
        datasets = ['train', 'dev', 'test']

    selected_datasets = {name: path for name, path in all_datasets.items() if name in datasets}

    if not selected_datasets:
        print("错误: 没有找到有效的数据集")
        return

    print(f"将处理以下数据集: {list(selected_datasets.keys())}")

    for dataset_name, json_file in selected_datasets.items():
        print(f"\n{'='*50}")
        print(f"开始处理 {dataset_name} 数据集...")

        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            print(f"加载了 {len(data)} 个样本")

            start_time = time.time()

            if use_multiprocess:
                print("使用多进程模式处理...")
                results = analyzer.analyze_contexts_multiprocess(
                    data,
                    max_samples=max_samples,
                    num_processes=num_processes
                )
            else:
                print("使用单进程模式处理...")
                results = analyzer.analyze_contexts(data, max_samples=max_samples)

            end_time = time.time()
            processing_time = end_time - start_time

            output_file = f"{output_dir}/context_gat_{dataset_name}_results.json"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

            print(f"{dataset_name} 数据集处理完成，结果已保存到: {output_file}")
            print(f"处理时间: {processing_time:.2f} 秒")
            print(f"平均处理速度: {len(results)/processing_time:.2f} 个样本/秒")

        except FileNotFoundError:
            print(f"警告: 数据文件 {json_file} 不存在，跳过处理")
            continue
        except Exception as e:
            print(f"处理 {dataset_name} 数据集时出现错误: {e}")
            continue

    print(f"\n{'='*50}")
    print("所有数据集处理完成！")
    print(f"{'='*50}")

    if use_multiprocess:
        print("多进程处理提示:")
        print("- 多进程适合处理大量数据，可以显著提升处理速度")
        print("- 每个进程都会创建独立的模型实例，占用更多内存")
        print("- 如果内存不足，可以减少进程数或使用单进程模式")
    else:
        print("单进程处理提示:")
        print("- 单进程模式占用内存较少，但处理速度较慢")
        print("- 适合处理小数据集或内存受限的环境")

if __name__ == "__main__":
    if hasattr(mp, 'set_start_method'):
        try:
            mp.set_start_method('spawn', force=True)
        except RuntimeError:
            pass  

    parser = argparse.ArgumentParser(description='Context GAT实体分析工具')
    parser.add_argument('--single-process', action='store_true',
                       help='使用单进程模式（默认多进程）')
    parser.add_argument('--processes', type=int, default=60,
                       help='指定进程数（默认自动确定）')
    parser.add_argument('--max-samples', type=int, default=-1,
                       help='最大处理样本数（-1表示全部）')
    parser.add_argument('--datasets', nargs='+', default=['train', 'dev', 'test'],
                       help='要处理的数据集（train, dev, test）')

    args = parser.parse_args()

    main(
        use_multiprocess=not args.single_process,
        num_processes=args.processes,
        max_samples=args.max_samples,
        datasets=args.datasets
    )
