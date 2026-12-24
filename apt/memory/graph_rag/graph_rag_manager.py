"""
GraphRAG管理器 - 基于泛图分析的知识图谱RAG系统
整合: 泛图 + Hodge-Laplacian + 图脑 + 向量检索

主要功能:
1. 知识图谱构建 (从文本/三元组)
2. 谱推理 (拓扑引导)
3. 图脑动力学查询
4. 混合检索 (向量+谱+拓扑)
5. 可视化和分析
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Any, Union
import logging
from pathlib import Path
import json

from .generalized_graph import GeneralizedGraph
from .hodge_laplacian import HodgeLaplacian
from .graph_brain import GraphBrainEngine

logger = logging.getLogger(__name__)


class GraphRAGManager:
    """
    GraphRAG管理器
    
    核心组件:
    - 泛图 (GG): 知识结构
    - Hodge-Laplacian: 谱特征
    - 图脑: 动力学查询
    - 向量存储: 嵌入检索 (可选)
    """
    
    def __init__(
        self,
        max_dimension: int = 2,
        T_cog: float = 1.0,
        enable_brain: bool = True,
        enable_spectral: bool = True
    ):
        """
        Args:
            max_dimension: 最大维度 (0=点, 1=边, 2=面)
            T_cog: 认知温度
            enable_brain: 启用图脑动力学
            enable_spectral: 启用谱分析
        """
        self.max_dimension = max_dimension
        
        # 核心组件
        self.gg = GeneralizedGraph(max_dimension=max_dimension)
        self.hodge: Optional[HodgeLaplacian] = None
        self.brain: Optional[GraphBrainEngine] = None
        
        self.enable_brain = enable_brain
        self.enable_spectral = enable_spectral
        
        # 索引映射
        self.entity_to_cell_id: Dict[str, str] = {}  # 实体 -> 0-细胞ID
        self.relation_to_cell_id: Dict[str, str] = {}  # 关系 -> 1-细胞ID
        self.fact_to_cell_id: Dict[str, str] = {}  # 事实 -> 2-细胞ID
        
        # 统计
        self.num_entities = 0
        self.num_relations = 0
        self.num_facts = 0
        
        logger.info(
            f"GraphRAG初始化: max_dim={max_dimension}, "
            f"brain={enable_brain}, spectral={enable_spectral}"
        )
    
    # ==================== 知识添加 ====================
    
    def add_triple(
        self,
        subject: str,
        predicate: str,
        object: str,
        metadata: Optional[Dict] = None
    ) -> bool:
        """
        添加知识三元组 (主体, 谓词, 客体)
        
        构建层次:
        - 0-细胞: 实体 (subject, object)
        - 1-细胞: 关系边 (subject -predicate-> object) 及其逆边 (object -predicate⁻¹-> subject)
        - 2-细胞: 事实 (整个三元组)，边界 = 正向边 + 逆边 构成的闭环
        
        Args:
            subject: 主体实体
            predicate: 谓词/关系
            object: 客体实体
            metadata: 附加元数据
        
        Returns:
            是否成功添加
        """
        # 添加实体 (0-细胞)
        subj_id = self._add_entity(subject)
        obj_id = self._add_entity(object)
        
        # 添加关系边 (1-细胞)
        rel_id = self._add_relation(subject, predicate, object, subj_id, obj_id)
        
        # 添加事实 (2-细胞)
        fact_id = self._add_fact(subject, predicate, object, rel_id, metadata)
        
        self.num_facts += 1
        
        logger.debug(f"添加三元组: ({subject}, {predicate}, {object})")
        
        return True
    
    def _add_entity(self, entity: str) -> str:
        """添加实体节点"""
        cell_id = f"entity:{entity}"
        
        if cell_id not in self.entity_to_cell_id.values():
            success = self.gg.add_cell(
                dimension=0,
                cell_id=cell_id,
                attributes={'name': entity, 'type': 'entity'}
            )
            
            if success:
                self.entity_to_cell_id[entity] = cell_id
                self.num_entities += 1
        
        return self.entity_to_cell_id.get(entity, cell_id)
    
    def _add_relation(
        self,
        subject: str,
        predicate: str,
        object: str,
        subj_id: str,
        obj_id: str
    ) -> str:
        """添加关系边"""
        rel_key = f"{subject}|{predicate}|{object}"
        
        if rel_key in self.relation_to_cell_id:
            return self.relation_to_cell_id[rel_key]
        
        cell_id = f"rel:{rel_key}"
        
        success = self.gg.add_cell(
            dimension=1,
            cell_id=cell_id,
            boundary_cells={subj_id, obj_id},
            attributes={
                'subject': subject,
                'predicate': predicate,
                'object': object,
                'type': 'relation'
            }
        )
        
        if success:
            self.relation_to_cell_id[rel_key] = cell_id
            self.num_relations += 1
        
        return cell_id
    
    def _add_fact(
        self,
        subject: str,
        predicate: str,
        object: str,
        rel_id: str,
        metadata: Optional[Dict]
    ) -> str:
        """
        添加事实 (2-细胞)
        
        2-细胞的边界必须是闭合的 1-链（∂∘∂=0）。只有一条关系边 s→o 的边界不闭合：
        它的端点 o - s ≠ 0，无法定向，且使 L_1 = B_1^T B_1 + B_2 B_2^T 在每条关系边上
        多出对角项，L_1 恒非奇异 → β_1 永远为 0，知识图中真实的关系环检测不到。
        
        做法: 三元组 (s, p, o) 蕴含逆读法 (o, p⁻¹, s)，为其建逆边 o→s，事实 2-细胞
        以 正向边 - 逆边 为边界（二边形圆盘，∂ = r - r⁻¹，端点相消，闭合）。
        - 不新增 0-细胞：实体查询、图脑 0 维状态不受影响
        - 每个事实加 1 条边 + 1 个面，同伦型不变：Betti 数反映实体关系图本身
          （β_0 = 连通分量数，β_1 = 独立关系环数）
        """
        fact_key = f"{subject}|{predicate}|{object}"
        
        if fact_key in self.fact_to_cell_id:
            return self.fact_to_cell_id[fact_key]
        
        cell_id = f"fact:{fact_key}"
        
        # 逆边 object -predicate⁻¹-> subject，与正向边端点相同
        inv_id = f"inv:{fact_key}"
        self.gg.add_cell(
            dimension=1,
            cell_id=inv_id,
            boundary_cells={self.entity_to_cell_id[subject], self.entity_to_cell_id[object]},
            attributes={
                'subject': object,
                'predicate': f"{predicate}⁻¹",
                'object': subject,
                'type': 'inverse_relation',
                'inverse_of': rel_id
            }
        )
        
        attributes = {
            'subject': subject,
            'predicate': predicate,
            'object': object,
            'type': 'fact'
        }
        
        if metadata:
            attributes.update(metadata)
        
        success = self.gg.add_cell(
            dimension=2,
            cell_id=cell_id,
            boundary_cells={rel_id, inv_id},
            attributes=attributes
        )
        
        if success:
            self.fact_to_cell_id[fact_key] = cell_id
        
        return cell_id
    
    def add_triples_batch(self, triples: List[Tuple[str, str, str]]):
        """批量添加三元组"""
        for subj, pred, obj in triples:
            self.add_triple(subj, pred, obj)
        
        logger.info(f"批量添加 {len(triples)} 个三元组")
    
    # ==================== 索引构建 ====================
    
    def build_indices(self):
        """构建索引 (Hodge-Laplacian + 图脑)"""
        logger.info("开始构建索引...")
        
        # 谱分析
        if self.enable_spectral:
            self.hodge = HodgeLaplacian(self.gg)
            
            # 计算Laplacian
            for p in range(self.max_dimension + 1):
                self.hodge.compute_laplacian(p)
            
            # 计算Betti数
            self.hodge.compute_betti_numbers()
            
            logger.info("Hodge-Laplacian计算完成")
            self.hodge.print_topology_report()
        
        # 图脑初始化
        if self.enable_brain:
            self.brain = GraphBrainEngine(self.gg)
            
            # 预演化 (达到初始稳态)
            logger.info("图脑预演化...")
            for _ in range(50):
                self.brain.evolve_step(dt=0.1)
            
            logger.info("图脑初始化完成")
            self.brain.print_state_report()
        
        self._indexed_signature = self._graph_signature()
        logger.info("索引构建完成")
    
    def _graph_signature(self) -> Tuple[int, ...]:
        """图规模指纹（各维细胞数）。细胞只增删、ID 不复用，规模不变即索引仍有效。"""
        return tuple(len(self.gg.get_all_cell_ids(p)) for p in range(self.gg.max_dimension + 1))
    
    # ==================== 查询 ====================
    
    def query(
        self,
        query_text: str,
        mode: str = "hybrid",
        top_k: int = 10,
        activate_strength: float = 1.0
    ) -> List[Dict]:
        """
        查询知识图谱
        
        Args:
            query_text: 查询文本
            mode: 查询模式
                - "spectral": 谱推理
                - "brain": 图脑动力学
                - "hybrid": 混合
            top_k: 返回前k个结果
            activate_strength: 激活强度
        
        Returns:
            查询结果列表 [{
                'entity': str,
                'score': float,
                'path': List[str],
                'explanation': str
            }, ...]
        """
        logger.info(f"查询: '{query_text}' (mode={mode})")
        
        results = []
        
        # 提取查询实体
        query_entities = self._extract_entities_from_text(query_text)
        
        if not query_entities:
            logger.warning("未识别到查询实体")
            return []
        
        # 获取对应的0-细胞索引
        query_indices = []
        for entity in query_entities:
            if entity in self.entity_to_cell_id:
                cell_id = self.entity_to_cell_id[entity]
                idx = self.gg.get_all_cell_ids(0).index(cell_id)
                query_indices.append(idx)
        
        if not query_indices:
            logger.warning("查询实体不在图谱中")
            return []
        
        # build_indices 之后又添加了知识: 谱与图脑的状态数组仍是旧图的尺寸，
        # 直接查询会越界（IndexError）。自动重建索引。
        if (self.hodge or self.brain) and getattr(self, '_indexed_signature', None) != self._graph_signature():
            logger.info("图谱在 build_indices 之后有变化，重建索引")
            self.build_indices()
        
        # 执行查询
        if mode == "spectral" and self.hodge:
            results = self._query_spectral(query_indices, top_k)
        
        elif mode == "brain" and self.brain:
            results = self._query_brain(query_indices, top_k, activate_strength)
        
        elif mode == "hybrid" and self.hodge and self.brain:
            results = self._query_hybrid(query_indices, top_k, activate_strength)
        
        else:
            # 回退到简单邻域查询
            results = self._query_simple(query_entities, top_k)
        
        return results
    
    def _extract_entities_from_text(self, text: str) -> List[str]:
        """从文本提取实体 (简单实现: 匹配已知实体)"""
        entities = []
        
        for entity in self.entity_to_cell_id.keys():
            if entity.lower() in text.lower():
                entities.append(entity)
        
        return entities
    
    def _query_spectral(self, query_indices: List[int], top_k: int,
                        diffusion_time: float = 1.0) -> List[Dict]:
        """
        谱推理查询：归一化 Laplacian 上的热核扩散
            score = exp(-t·L_sym)·e_q = Σ_k e^{-t·λ_k} v_k v_k^T e_q,
            L_sym = D^{-1/2} L_0 D^{-1/2}
        即对查询信号做谱低通滤波，高频分量按 e^{-tλ} 平滑衰减。
        
        原实现把 e_q 投影到未归一化 L_0 最小的 k 个特征向量上（硬截断低通）。
        未归一化 Laplacian 的低频特征向量在悬挂（度为 1）的顶点上幅值最大，
        结果系统性偏向叶子节点: 查询 Python 时它的三个叶子邻居都排在 Python 之前，
        200 实体随机图上查询节点排第一的比例只有 2%。
        
        实测（R-precision = 前 deg(q) 个结果中直接邻居的占比）:
        旧: 小图 40% / basic_usage 44% / 随机图 8%，查询排第一 100% / 50% / 2%
        新: 三者均 100%，查询排第一均 100%；t ∈ [0.5, 2] 结果稳定
        expm_multiply 直接计算矩阵指数作用于向量，不需要特征分解。
        """
        import scipy.sparse as sp
        from scipy.sparse.linalg import expm_multiply
        
        logger.debug("执行谱推理查询")
        
        L = sp.csr_matrix(self.hodge.compute_laplacian(0), dtype=np.float64)
        n = L.shape[0]
        d = L.diagonal()
        d_inv_sqrt = np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1e-300)), 0.0)
        Dm = sp.diags(d_inv_sqrt)
        L_sym = (Dm @ L @ Dm).tocsc()
        
        query_vec = np.zeros(n)
        query_vec[query_indices] = 1.0
        scores = expm_multiply(-diffusion_time * L_sym, query_vec)
        
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        cell_ids = self.gg.get_all_cell_ids(0)
        for idx in top_indices:
            cell = self.gg.get_cell(0, cell_ids[idx])
            results.append({
                'entity': cell.attributes.get('name', cell_ids[idx]),
                'score': float(scores[idx]),
                'path': [],
                'explanation': '谱推理相关（热核扩散）'
            })
        
        return results
    
    def _query_brain(
        self,
        query_indices: List[int],
        top_k: int,
        strength: float
    ) -> List[Dict]:
        """
        图脑动力学查询：按查询引起的响应排序，而不是按绝对势能排序。
        
        build_indices 预演化后，势能已集中到吸引子（中心节点），绝对势能排序主要反映
        这个与查询无关的先验（小图上查询"互联网"，它本身不在前三；200 实体随机图上
        前 deg(q) 个结果只有 48% 是查询的直接邻居）。
        
        做法: 同一起点、同一随机数状态下各演化一次（isolated() 恢复 RNG，噪声完全相同）
        - 基线: 不激活
        - 激活: activate_cells 后演化
        响应 = P_激活 - c·P_基线，c = 1/(1 + strength·|q|) 是 activate_cells 归一化
        对其余节点的缩放系数，使未受查询影响的节点响应为 0。
        
        实测（每图 3 个随机种子，R-precision = 前 deg(q) 个结果中直接邻居的占比）:
        小图 60% → 90%（随机 40%），200 实体随机图 48% → 99%（随机 3%），查询节点
        排第一的比例 60% → 100%。代价是演化步数翻倍。
        """
        logger.debug("执行图脑查询")
        steps = 20
        
        with self.brain.isolated():
            for _ in range(steps):
                self.brain.evolve_step(dt=0.1)
            baseline = self.brain.state.potentials[0].copy()
        
        with self.brain.isolated():
            self.brain.activate_cells(0, query_indices, strength)
            for _ in range(steps):
                self.brain.evolve_step(dt=0.1)
            activated = self.brain.state.potentials[0].copy()
        
        c = 1.0 / (1.0 + strength * len(set(query_indices)))
        response = activated - c * baseline
        
        cell_ids = self.brain._cell_ids(0)
        order = np.argsort(response)[::-1][:top_k]
        
        results = []
        for i in order:
            cell = self.gg.get_cell(0, cell_ids[i])
            results.append({
                'entity': cell.attributes.get('name', cell_ids[i]),
                'score': float(response[i]),
                'path': [],
                'explanation': '图脑激活响应（相对未激活基线）'
            })
        
        return results
    
    def _query_hybrid(
        self,
        query_indices: List[int],
        top_k: int,
        strength: float
    ) -> List[Dict]:
        """混合查询 (谱+图脑)"""
        logger.debug("执行混合查询")
        
        # 谱查询
        spectral_results = self._query_spectral(query_indices, top_k * 2)
        
        # 图脑查询
        brain_results = self._query_brain(query_indices, top_k * 2, strength)
        
        # 融合结果 (加权组合)
        # 两路得分量纲不同（热核值 vs 势能响应），各自按最大值归一化到 [0, 1] 后再等权相加
        entity_scores = {}
        
        for part in (spectral_results, brain_results):
            top = max((r['score'] for r in part), default=0.0)
            if top <= 0:
                continue
            for res in part:
                entity = res['entity']
                entity_scores[entity] = entity_scores.get(entity, 0) + 0.5 * res['score'] / top
        
        # 排序
        sorted_entities = sorted(
            entity_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]
        
        results = [
            {
                'entity': entity,
                'score': score,
                'path': [],
                'explanation': '谱推理+图脑动力学'
            }
            for entity, score in sorted_entities
        ]
        
        return results
    
    def _query_simple(self, query_entities: List[str], top_k: int) -> List[Dict]:
        """简单邻域查询"""
        logger.debug("执行简单邻域查询")
        
        results = []
        
        for entity in query_entities:
            if entity not in self.entity_to_cell_id:
                continue
            
            cell_id = self.entity_to_cell_id[entity]
            
            # 获取邻居（共享一条关系边的实体）；排序使结果不依赖集合的哈希顺序
            neighbors = sorted(self.gg.get_neighbors(0, cell_id))

            for nb_id in neighbors[:top_k]:
                nb_cell = self.gg.get_cell(0, nb_id)
                
                results.append({
                    'entity': nb_cell.attributes.get('name', nb_id),
                    'score': 1.0,
                    'path': [entity],
                    'explanation': '直接邻居'
                })
        
        return results[:top_k]
    
    # ==================== 知识空洞检测 ====================

    def find_knowledge_holes(self, max_holes: int = 10) -> Dict[str, Any]:
        """
        检测知识空洞：实体关系图中"没有捷径的关系环"，并给出候选缺失关系。

        直接用 compute_betti_numbers() 不能回答这个问题:
        - β_2: 只由三元组构成的图永远为 0（事实细胞是二边形圆盘，围不出空腔）
        - β_1: 存储复形的 β_1 把两种不是空洞的环也算进去了:
          * 平行关系 —— 同一对实体间的多个谓词（APT-支持-知识图谱 / APT-集成-知识图谱）
          * 三角环 —— 三个实体两两相关，推理链已经闭合

        做法（用知识图谱自身的结构区分真空洞）:
        1. 平行关系合并为一条无向边，得到简单实体图 G（忽略自环和逆边）
        2. 用 2-细胞填满 G 中所有三角形（flag 复形的 2-骨架）
        3. 空洞数 = 该复形的 β_1 = |E| - rank(∂_1) - rank(∂_2)，
           rank(∂_1) = |V| - 连通分量数，rank(∂_2) 按连通块精确求秩
        4. 代表环: 对每条边求"去掉该边后两端点的最短路"得到经过该边的最短环
           （最短环无弦，即环上不相邻的实体之间确实没有关系），按长度排序；
           再补上生成树基本环保证能张成全部同调类。逐个计算调和投影
           h = z - ∂_2·argmin‖∂_2 y - z‖（z 是边界 ⇔ h = 0），与已选环的投影线性无关才保留
        5. 每个空洞的候选缺失关系 = 环上不相邻、图中也不相连的实体对

        Args:
            max_holes: 最多返回多少个代表环（num_holes 总是完整计数）

        Returns:
            {
              'num_holes': int,              # 空洞数（独立的无捷径关系环）
              'num_entities': int, 'num_entity_pairs': int, 'num_triangles': int,
              'holes': [{
                  'entities': [str, ...],    # 环上实体，按环的顺序
                  'relations': [[(s, p, o), ...], ...],  # 每段相邻实体间的三元组
                  'length': int,
                  'missing_links': [(str, str), ...],    # 候选缺失关系
              }, ...]
            }
        """
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
        from collections import deque
        from scipy.sparse.csgraph import connected_components

        # ---- 1. 简单实体图 ----
        ent_ids = self.gg.get_all_cell_ids(0)
        vidx = {cid: i for i, cid in enumerate(ent_ids)}
        names = [self.gg.get_cell(0, cid).attributes.get('name', cid) for cid in ent_ids]
        n_v = len(ent_ids)

        pair_rel: Dict[Tuple[int, int], List[Tuple[str, str, str]]] = {}
        for eid in self.gg.get_all_cell_ids(1):
            cell = self.gg.get_cell(1, eid)
            if 'inverse_of' in cell.attributes:
                continue
            ends = [vidx[b] for b in cell.boundary if b in vidx]
            if len(ends) != 2:
                continue  # 自环 / 超边
            a, b = sorted(ends)
            at = cell.attributes
            triple = (at.get('subject', names[a]), at.get('predicate', at.get('relation', '')),
                      at.get('object', names[b]))
            pair_rel.setdefault((a, b), []).append(triple)

        edges = sorted(pair_rel)
        eidx = {e: i for i, e in enumerate(edges)}
        n_e = len(edges)
        adj: List[set] = [set() for _ in range(n_v)]
        for a, b in edges:
            adj[a].add(b)
            adj[b].add(a)

        result: Dict[str, Any] = {
            'num_holes': 0, 'num_entities': n_v, 'num_entity_pairs': n_e,
            'num_triangles': 0, 'holes': [],
        }
        if n_e == 0:
            return result

        # ---- 2. 三角形 (a<b<c)，∂(abc) = ab + bc - ac ----
        tri_rows, tri_cols, tri_vals = [], [], []
        n_t = 0
        for a, b in edges:
            for c in adj[a] & adj[b]:
                if c > b:
                    for e, sgn in (((a, b), 1.0), ((b, c), 1.0), ((a, c), -1.0)):
                        tri_rows.append(eidx[e])
                        tri_cols.append(n_t)
                        tri_vals.append(sgn)
                    n_t += 1
        B2 = sp.csr_matrix((tri_vals, (tri_rows, tri_cols)), shape=(n_e, n_t))
        result['num_triangles'] = n_t

        # ---- 3. β_1 = |E| - (|V| - cc) - rank(∂_2) ----
        A = sp.csr_matrix((np.ones(n_e), ([a for a, _ in edges], [b for _, b in edges])),
                          shape=(n_v, n_v))
        n_cc = connected_components(A, directed=False)[0]
        rank_b2 = HodgeLaplacian._sparse_rank(B2, 1e-9) if n_t else 0
        n_holes = n_e - (n_v - n_cc) - rank_b2
        result['num_holes'] = int(n_holes)
        if n_holes == 0 or max_holes <= 0:
            return result

        # ---- 4. 代表环 ----
        def shortest_path(src, dst, banned_edge):
            prev = {src: None}
            q = deque([src])
            while q:
                x = q.popleft()
                if x == dst:
                    break
                for y in adj[x]:
                    if y not in prev and tuple(sorted((x, y))) != banned_edge:
                        prev[y] = x
                        q.append(y)
            if dst not in prev:
                return None
            path = [dst]
            while prev[path[-1]] is not None:
                path.append(prev[path[-1]])
            return path[::-1]

        def cycle_vector(cyc):
            z = np.zeros(n_e)
            for x, y in zip(cyc, cyc[1:] + cyc[:1]):
                a, b = (x, y) if x < y else (y, x)
                z[eidx[(a, b)]] += 1.0 if x < y else -1.0
            return z

        candidates = []
        seen = set()
        for a, b in edges:
            p = shortest_path(a, b, (a, b))
            if p is None or len(p) < 4:  # 无环 / 三角形（已填充，必为边界）
                continue
            key = frozenset(p)
            if key not in seen:
                seen.add(key)
                candidates.append(p)
        candidates.sort(key=len)
        # 生成树基本环：与上面的最短环一起保证张成全部同调类
        parent = [-2] * n_v
        depth = [0] * n_v
        for r in range(n_v):
            if parent[r] != -2:
                continue
            parent[r] = -1
            q = deque([r])
            while q:
                x = q.popleft()
                for y in adj[x]:
                    if parent[y] == -2:
                        parent[y], depth[y] = x, depth[x] + 1
                        q.append(y)
        for a, b in edges:
            if parent[a] == b or parent[b] == a:
                continue
            pa, pb = [a], [b]
            while pa[-1] != pb[-1]:
                if depth[pa[-1]] >= depth[pb[-1]]:
                    pa.append(parent[pa[-1]])
                else:
                    pb.append(parent[pb[-1]])
            cyc = pa + pb[-2::-1]
            if len(cyc) >= 4 and frozenset(cyc) not in seen:
                seen.add(frozenset(cyc))
                candidates.append(cyc)

        want = min(n_holes, max_holes)
        basis: List[np.ndarray] = []
        for cyc in candidates:
            z = cycle_vector(cyc)
            h = z - B2 @ spla.lsqr(B2, z, atol=1e-12, btol=1e-12)[0] if n_t else z
            r = h.copy()
            for q_vec in basis:
                r -= (q_vec @ r) * q_vec
            if np.linalg.norm(r) <= 1e-6 * np.linalg.norm(z):
                continue  # 是边界，或与已选空洞同调
            basis.append(r / np.linalg.norm(r))

            missing = []
            L = len(cyc)
            for i in range(L):
                for j in range(i + 2, L):
                    if i == 0 and j == L - 1:
                        continue  # 环上相邻
                    if cyc[j] not in adj[cyc[i]]:
                        missing.append((names[cyc[i]], names[cyc[j]]))
            result['holes'].append({
                'entities': [names[x] for x in cyc],
                'relations': [pair_rel[tuple(sorted((x, y)))]
                              for x, y in zip(cyc, cyc[1:] + cyc[:1])],
                'length': L,
                'missing_links': missing,
            })
            if len(basis) >= want:
                break

        return result

    # ==================== 统计与可视化 ====================
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        stats = {
            'num_entities': self.num_entities,
            'num_relations': self.num_relations,
            'num_facts': self.num_facts,
            'graph_stats': self.gg.get_statistics()
        }
        
        if self.hodge:
            stats['topology'] = self.hodge.get_topology_summary()
        
        if self.brain:
            stats['brain'] = self.brain.get_evolution_summary()
        
        return stats
    
    def print_summary(self):
        """打印摘要"""
        print("=" * 70)
        print("GraphRAG 摘要")
        print("=" * 70)
        
        print(f"\n知识图谱规模:")
        print(f"  实体数: {self.num_entities}")
        print(f"  关系数: {self.num_relations}")
        print(f"  事实数: {self.num_facts}")
        
        print("\n")
        print(self.gg.summary())
        
        if self.hodge:
            print("\n")
            self.hodge.print_topology_report()
        
        if self.brain:
            print("\n")
            self.brain.print_state_report()
        
        print("=" * 70)
    
    # ==================== 持久化 ====================
    
    def save(self, save_dir: str):
        """保存到目录"""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # 保存泛图
        self.gg.save_to_file(str(save_path / "generalized_graph.pkl"))
        
        # 保存索引映射
        with open(save_path / "indices.json", 'w', encoding='utf-8') as f:
            json.dump({
                'entity_to_cell_id': self.entity_to_cell_id,
                'relation_to_cell_id': self.relation_to_cell_id,
                'fact_to_cell_id': self.fact_to_cell_id,
                'num_entities': self.num_entities,
                'num_relations': self.num_relations,
                'num_facts': self.num_facts
            }, f, ensure_ascii=False, indent=2)
        
        logger.info(f"GraphRAG已保存到: {save_dir}")
    
    @classmethod
    def load(cls, save_dir: str) -> 'GraphRAGManager':
        """从目录加载"""
        save_path = Path(save_dir)
        
        # 加载泛图
        gg = GeneralizedGraph.load_from_file(str(save_path / "generalized_graph.pkl"))
        
        # 旧版本保存的图: 事实细胞边界只有一条关系边，补建逆边使其闭合
        gg.close_open_fact_cells()
        
        # 创建管理器
        manager = cls(max_dimension=gg.max_dimension)
        manager.gg = gg
        
        # 加载索引
        with open(save_path / "indices.json", 'r', encoding='utf-8') as f:
            data = json.load(f)
            manager.entity_to_cell_id = data['entity_to_cell_id']
            manager.relation_to_cell_id = data['relation_to_cell_id']
            manager.fact_to_cell_id = data['fact_to_cell_id']
            manager.num_entities = data['num_entities']
            manager.num_relations = data['num_relations']
            manager.num_facts = data['num_facts']
        
        logger.info(f"GraphRAG已加载: {save_dir}")
        
        return manager


if __name__ == "__main__":
    # 测试代码
    logging.basicConfig(level=logging.INFO)
    
    print("=== 测试GraphRAG系统 ===\n")
    
    # 创建管理器
    rag = GraphRAGManager(max_dimension=2, enable_brain=True, enable_spectral=True)
    
    # 添加知识
    triples = [
        ("爱因斯坦", "提出", "相对论"),
        ("相对论", "属于", "物理学"),
        ("相对论", "描述", "时空"),
        ("爱因斯坦", "获得", "诺贝尔奖"),
        ("诺贝尔奖", "属于", "物理学"),
        ("量子力学", "属于", "物理学"),
        ("量子力学", "研究", "微观世界")
    ]
    
    rag.add_triples_batch(triples)
    
    # 构建索引
    rag.build_indices()
    
    # 查询
    print("\n" + "=" * 70)
    results = rag.query("爱因斯坦 物理学", mode="hybrid", top_k=5)
    
    print("\n查询结果:")
    for i, res in enumerate(results, 1):
        print(f"{i}. {res['entity']} (score={res['score']:.4f}) - {res['explanation']}")
    
    # 摘要
    print("\n")
    rag.print_summary()
