"""
泛图 (Generalized Graph) - 核心数据结构
基于GGA理论的统一图表示框架

支持:
- 普通图 (P=1)
- 超图 (任意p-细胞)
- 单纯复形
- CW复形
- 时空层图/网格
"""

import numpy as np
import scipy.sparse as sp
from typing import Dict, List, Set, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
from collections import defaultdict
import pickle
import logging

logger = logging.getLogger(__name__)


@dataclass
class Cell:
    """p-细胞：泛图的基本单元"""
    cell_id: str
    dimension: int  # p维
    boundary: Set[str]  # 边界细胞ID集合
    weight: float = 1.0
    potential: float = 0.0
    attributes: Dict[str, Any] = field(default_factory=dict)
    
    def __hash__(self):
        return hash(self.cell_id)
    
    def __eq__(self, other):
        return self.cell_id == other.cell_id


class GeneralizedGraph:
    """
    泛图 G = ({I_p}_{p=0}^P, ∂, τ, w, O)
    
    组件:
    - I_p: p维细胞集合 (点/边/面/体...)
    - ∂: 边界映射 (满足链复形条件)
    - τ: 取向
    - w: 权重
    - O: 结构运算库
    """
    
    def __init__(self, max_dimension: int = 3):
        """
        Args:
            max_dimension: 最高维度P (0=点, 1=边, 2=面, 3=体)
        """
        self.max_dimension = max_dimension
        
        # 各维度的细胞集合 {p: {cell_id: Cell}}
        self.cells: Dict[int, Dict[str, Cell]] = {
            p: {} for p in range(max_dimension + 1)
        }
        
        # 边界映射缓存 {(p, cell_id): boundary_cells}
        self.boundary_cache: Dict[Tuple[int, str], Set[str]] = {}
        
        # 关联矩阵缓存 {p: sparse_matrix}
        self.incidence_matrices: Dict[int, sp.spmatrix] = {}
        
        # Laplacian缓存
        self.laplacians: Dict[int, sp.spmatrix] = {}
        
        # 统计信息
        self.stats = {
            'num_cells_by_dim': [0] * (max_dimension + 1),
            'num_boundaries': 0,
            'avg_degree_by_dim': [0.0] * (max_dimension + 1)
        }
        
        logger.info(f"初始化泛图: max_dimension={max_dimension}")
    
    # ==================== 基础操作 ====================
    
    def add_cell(
        self,
        dimension: int,
        cell_id: str,
        boundary_cells: Optional[Set[str]] = None,
        weight: float = 1.0,
        potential: float = 0.0,
        attributes: Optional[Dict] = None
    ) -> bool:
        """
        添加p-细胞
        
        Args:
            dimension: 维度p
            cell_id: 唯一标识符
            boundary_cells: 边界细胞ID集合 (∂_p: I_p -> P(I_{p-1}))
            weight: 权重
            potential: 势能
            attributes: 附加属性
        
        Returns:
            是否成功添加
        """
        if dimension < 0 or dimension > self.max_dimension:
            logger.error(f"维度超出范围: {dimension}")
            return False
        
        if cell_id in self.cells[dimension]:
            logger.warning(f"细胞已存在: {cell_id}")
            return False
        
        # 验证边界细胞存在性 (链复形条件)
        if boundary_cells and dimension > 0:
            for b_id in boundary_cells:
                if b_id not in self.cells[dimension - 1]:
                    logger.error(f"边界细胞不存在: {b_id}")
                    return False
        
        # 创建细胞
        cell = Cell(
            cell_id=cell_id,
            dimension=dimension,
            boundary=boundary_cells or set(),
            weight=weight,
            potential=potential,
            attributes=attributes or {}
        )
        
        self.cells[dimension][cell_id] = cell
        self.boundary_cache[(dimension, cell_id)] = cell.boundary
        
        # 更新统计
        self.stats['num_cells_by_dim'][dimension] += 1
        self.stats['num_boundaries'] += len(cell.boundary)
        
        # 清除缓存
        self._invalidate_cache()
        
        return True
    
    def get_cell(self, dimension: int, cell_id: str) -> Optional[Cell]:
        """获取细胞"""
        return self.cells[dimension].get(cell_id)
    
    def remove_cell(self, dimension: int, cell_id: str) -> bool:
        """删除细胞 (级联删除依赖它的高维细胞)"""
        if cell_id not in self.cells[dimension]:
            return False
        
        # 级联删除
        for p in range(dimension + 1, self.max_dimension + 1):
            cells_to_remove = []
            for cid, cell in self.cells[p].items():
                if cell_id in cell.boundary:
                    cells_to_remove.append(cid)
            
            for cid in cells_to_remove:
                self.remove_cell(p, cid)
        
        # 删除细胞
        del self.cells[dimension][cell_id]
        del self.boundary_cache[(dimension, cell_id)]
        
        # 更新统计
        self.stats['num_cells_by_dim'][dimension] -= 1
        self._invalidate_cache()
        
        return True
    
    def update_weight(self, dimension: int, cell_id: str, weight: float):
        """更新细胞权重"""
        if cell := self.get_cell(dimension, cell_id):
            cell.weight = weight
            self._invalidate_cache()
    
    def update_potential(self, dimension: int, cell_id: str, potential: float):
        """更新细胞势能"""
        if cell := self.get_cell(dimension, cell_id):
            cell.potential = potential
    
    # ==================== 批量操作 ====================
    
    def add_cells_batch(self, cells_data: List[Tuple[int, str, Set[str], float]]):
        """批量添加细胞 (效率优化)"""
        for dimension, cell_id, boundary, weight in cells_data:
            self.add_cell(dimension, cell_id, boundary, weight)
    
    def get_cells_by_dimension(self, dimension: int) -> Dict[str, Cell]:
        """获取某维度的所有细胞"""
        return self.cells[dimension]
    
    def get_all_cell_ids(self, dimension: int) -> List[str]:
        """获取某维度所有细胞ID"""
        return list(self.cells[dimension].keys())
    
    # ==================== 拓扑查询 ====================
    
    def get_boundary(self, dimension: int, cell_id: str) -> Set[str]:
        """获取细胞边界 ∂_p(cell)"""
        return self.boundary_cache.get((dimension, cell_id), set())
    
    def get_coboundary(self, dimension: int, cell_id: str) -> Set[str]:
        """获取细胞的上边界 (哪些细胞以它为边界)"""
        coboundary = set()
        if dimension >= self.max_dimension:
            # 最高维细胞没有上边界（self.cells 中不存在 max_dimension+1 这一层）
            return coboundary
        for cid, cell in self.cells[dimension + 1].items():
            if cell_id in cell.boundary:
                coboundary.add(cid)
        return coboundary
    
    def get_neighbors(self, dimension: int, cell_id: str) -> Set[str]:
        """
        获取同维邻居
        
        p≥1: 共享至少一个边界细胞（下邻接）
        p=0: 顶点没有边界，下邻接恒为空；改用上邻接——共享一条 1-细胞的顶点，
             即普通图意义下的相邻实体（旧实现返回空集，依赖它的邻域查询永远无结果）
        """
        cell = self.get_cell(dimension, cell_id)
        if not cell:
            return set()
        
        if dimension == 0:
            neighbors = set()
            for edge_id in self.get_coboundary(0, cell_id):
                neighbors.update(self.get_cell(1, edge_id).boundary)
            neighbors.discard(cell_id)
            return neighbors
        
        neighbors = set()
        # 找所有共享至少一个边界细胞的同维细胞
        for boundary_id in cell.boundary:
            coboundary = self.get_coboundary(dimension - 1, boundary_id)
            neighbors.update(coboundary)
        
        neighbors.discard(cell_id)  # 移除自己
        return neighbors
    
    def compute_degree(self, dimension: int, cell_id: str) -> int:
        """计算细胞的度数 (边界+上边界)"""
        boundary = self.get_boundary(dimension, cell_id)
        coboundary = self.get_coboundary(dimension, cell_id)
        return len(boundary) + len(coboundary)
    
    # ==================== 链复形 ====================
    
    def verify_chain_complex(self) -> bool:
        """
        验证链复形条件 ∂_{p-1} ∘ ∂_p = 0（边界的边界为零），对所有 p ≥ 2。
        
        用带取向的关联矩阵检查 B_{p-1} @ B_p == 0。compute_incidence_matrix 会为每个
        p≥2 细胞求使边界闭合的取向；边界不闭合（无法定向）的细胞会让乘积非零。
        旧实现无论如何都返回 True。
        
        Returns:
            是否满足；不满足时以 warning 列出违例细胞
        """
        ok = True
        for p in range(2, self.max_dimension + 1):
            B_pm1 = self.compute_incidence_matrix(p - 1)
            B_p = self.compute_incidence_matrix(p)
            if B_pm1.nnz == 0 or B_p.nnz == 0:
                continue
            prod = sp.csr_matrix(B_pm1 @ B_p)
            prod.eliminate_zeros()
            if prod.nnz:
                bad_cols = np.unique(prod.tocoo().col)
                ids = self.get_all_cell_ids(p)
                bad = [ids[j] for j in bad_cols]
                logger.warning(
                    f"∂_{p-1}∘∂_{p} ≠ 0: {len(bad)} 个 {p}-细胞的边界不闭合，"
                    f"如 {bad[:5]}"
                )
                ok = False
        return ok
    
    # ==================== 关联矩阵 ====================
    
    def compute_incidence_matrix(self, dimension: int) -> sp.spmatrix:
        """
        计算 p-维关联矩阵 B_p: I_p -> I_{p-1}
        
        B[i, j] = 边界关系系数
        行: (p-1)-细胞
        列: p-细胞
        
        Returns:
            稀疏矩阵 (COO格式)
        """
        if dimension == 0:
            return sp.csr_matrix((0, len(self.cells[0])))
        
        if dimension in self.incidence_matrices:
            return self.incidence_matrices[dimension]
        
        # 构建索引映射
        cells_p = self.get_all_cell_ids(dimension)
        cells_pm1 = self.get_all_cell_ids(dimension - 1)
        
        cell_to_idx_p = {cid: i for i, cid in enumerate(cells_p)}
        cell_to_idx_pm1 = {cid: i for i, cid in enumerate(cells_pm1)}
        
        # 构建稀疏矩阵（带取向 τ = ±1）
        # 不带取向时 L_0 = B_1 B_1^T = D + A（无符号拉普拉斯），Betti 数在
        # 含奇环的图上出错（三角形得到 β=[0,0,0]）。
        B_lower = self.compute_incidence_matrix(dimension - 1).tocsc() if dimension >= 2 else None
        rows, cols, data = [], [], []
        unclosed = []

        for j, cid in enumerate(cells_p):
            cell = self.get_cell(dimension, cid)
            b_ids = sorted(cell.boundary)
            b_idx = [cell_to_idx_pm1[b] for b in b_ids]

            if dimension == 1:
                signs = self._orient_edge(b_idx)
            else:
                signs = self._orient_cell(b_idx, B_lower)
                if signs is None:
                    unclosed.append(cid)
                    signs = [1.0] * len(b_idx)

            for i, s in zip(b_idx, signs):
                rows.append(i)
                cols.append(j)
                data.append(s)

        if unclosed:
            logger.warning(
                f"B_{dimension}: {len(unclosed)} 个 {dimension}-细胞的边界不闭合 "
                f"(∂∘∂≠0，如 {unclosed[0]})，无法定向，取向按 +1 处理；"
                f"这些细胞相关的 β_{dimension-1}/β_{dimension} 不具拓扑意义"
            )
        
        n_rows = len(cells_pm1)
        n_cols = len(cells_p)
        
        B = sp.coo_matrix(
            (data, (rows, cols)),
            shape=(n_rows, n_cols)
        ).tocsr()
        B.eliminate_zeros()  # 自环边的取向系数为 0，不保留显式零
        
        self.incidence_matrices[dimension] = B
        logger.info(f"计算关联矩阵 B_{dimension}: shape={B.shape}, nnz={B.nnz}")
        
        return B
    
    def close_open_fact_cells(self) -> int:
        """
        修复边界不闭合的事实 2-细胞（旧版本构建/保存的图）。
        
        旧版本的事实细胞边界只有一条关系边 s→o（∂∘∂≠0，β_1 恒为 0）。新版本为每个事实
        建逆边 o→s，事实以 正向边 - 逆边 为边界。本方法对"边界恰为一条普通边（两端点）"
        的 2-细胞补建逆边，与 GraphRAGManager._add_fact / from_knowledge_triples 的结构一致。
        
        Returns:
            修复的细胞数
        """
        if self.max_dimension < 2:
            return 0
        fixed = 0
        for fid in list(self.get_all_cell_ids(2)):
            fact = self.get_cell(2, fid)
            if len(fact.boundary) != 1:
                continue
            (rel_id,) = tuple(fact.boundary)
            rel = self.get_cell(1, rel_id)
            if rel is None or len(rel.boundary) != 2 or 'inverse_of' in rel.attributes:
                continue
            key = fid[len('fact:'):] if fid.startswith('fact:') else fid
            inv_id = f"inv:{key}"
            at = rel.attributes
            self.add_cell(
                1, inv_id,
                boundary_cells=set(rel.boundary),
                attributes={
                    'subject': at.get('object'),
                    'predicate': f"{at.get('predicate', at.get('relation', ''))}⁻¹",
                    'object': at.get('subject'),
                    'type': 'inverse_relation',
                    'inverse_of': rel_id,
                },
            )
            new_boundary = {rel_id, inv_id}
            fact.boundary = new_boundary
            self.boundary_cache[(2, fid)] = new_boundary
            fixed += 1
        if fixed:
            self._invalidate_cache()
            logger.info(f"已闭合 {fixed} 个旧版事实细胞的边界（补建逆边）")
        return fixed
    
    @staticmethod
    def _orient_edge(b_idx: List[int]) -> List[float]:
        """
        1-细胞取向: 边界 {u, v}（按 ID 排序）记为 v - u，即 [-1, +1]。
        取向的选择不影响 L_0 = B_1 B_1^T = D - A 和 Betti 数。
        自环（边界只有一个点）: ∂ = u - u = 0。
        """
        if len(b_idx) == 2:
            return [-1.0, 1.0]
        if len(b_idx) == 1:
            return [0.0]
        # 超边（>2 个端点）没有标准的链复形取向，保持 +1
        return [1.0] * len(b_idx)

    @staticmethod
    def _orient_cell(b_idx: List[int], B_lower: sp.spmatrix) -> Optional[List[float]]:
        """
        p≥2 细胞取向: 为每个边界 (p-1)-细胞选符号 s_k，使 ∂_{p-1}(Σ s_k e_k) = 0。

        闭合边界上每个 (p-2)-面恰好被两个边界细胞共享，约束
            s_a·B[v,a] + s_b·B[v,b] = 0
        沿共享面 BFS 传播符号。若某个面被 ≠2 个边界细胞覆盖或约束矛盾，
        说明边界不闭合（不是合法的 p-细胞），返回 None。
        """
        sub = B_lower[:, b_idx].tocsr()
        face_members: Dict[int, List[Tuple[int, float]]] = {}
        coo = sub.tocoo()
        for v, k, val in zip(coo.row, coo.col, coo.data):
            if val != 0:
                face_members.setdefault(int(v), []).append((int(k), float(val)))

        m = len(b_idx)
        adj: Dict[int, List[Tuple[int, float]]] = {k: [] for k in range(m)}
        for members in face_members.values():
            if len(members) != 2:
                return None
            (a, va), (b, vb) = members
            # s_b = -s_a·va/vb
            adj[a].append((b, -va / vb))
            adj[b].append((a, -vb / va))

        signs: List[Optional[float]] = [None] * m
        for start in range(m):
            if signs[start] is not None:
                continue
            signs[start] = 1.0
            queue = [start]
            while queue:
                a = queue.pop()
                for b, ratio in adj[a]:
                    want = signs[a] * ratio
                    if signs[b] is None:
                        signs[b] = want
                        queue.append(b)
                    elif signs[b] != want:
                        return None
        return signs

    # ==================== 工具方法 ====================

    def _invalidate_cache(self):
        """清除缓存"""
        self.incidence_matrices.clear()
        self.laplacians.clear()
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        stats = self.stats.copy()
        stats['total_cells'] = sum(stats['num_cells_by_dim'])
        
        # 计算平均度数
        for p in range(self.max_dimension + 1):
            if stats['num_cells_by_dim'][p] > 0:
                total_degree = sum(
                    self.compute_degree(p, cid)
                    for cid in self.get_all_cell_ids(p)
                )
                stats['avg_degree_by_dim'][p] = total_degree / stats['num_cells_by_dim'][p]
        
        return stats
    
    def summary(self) -> str:
        """生成摘要字符串"""
        stats = self.get_statistics()
        lines = [
            "=== 泛图摘要 ===",
            f"最大维度: {self.max_dimension}",
            f"总细胞数: {stats['total_cells']}",
        ]
        
        for p in range(self.max_dimension + 1):
            lines.append(
                f"  {p}-细胞: {stats['num_cells_by_dim'][p]} "
                f"(平均度数: {stats['avg_degree_by_dim'][p]:.2f})"
            )
        
        lines.append(f"边界关系数: {stats['num_boundaries']}")
        
        return "\n".join(lines)
    
    # ==================== 持久化 ====================
    
    def save_to_file(self, filepath: str):
        """保存到文件"""
        data = {
            'max_dimension': self.max_dimension,
            'cells': self.cells,
            'boundary_cache': self.boundary_cache,
            'stats': self.stats
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        
        logger.info(f"泛图已保存到: {filepath}")
    
    @classmethod
    def load_from_file(cls, filepath: str) -> 'GeneralizedGraph':
        """从文件加载"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        gg = cls(max_dimension=data['max_dimension'])
        gg.cells = data['cells']
        gg.boundary_cache = data['boundary_cache']
        gg.stats = data['stats']
        
        logger.info(f"泛图已加载: {filepath}")
        return gg
    
    # ==================== 从其他格式构建 ====================
    
    @classmethod
    def from_edge_list(cls, edges: List[Tuple[str, str]], directed: bool = False):
        """
        从边列表构建普通图 (P=1)
        
        Args:
            edges: [(source, target), ...]
            directed: 是否有向
        """
        gg = cls(max_dimension=1)
        
        # 收集所有节点
        nodes = set()
        for src, tgt in edges:
            nodes.add(src)
            nodes.add(tgt)
        
        # 添加0-细胞 (节点)
        for node in nodes:
            gg.add_cell(0, node)
        
        # 添加1-细胞 (边)
        # 每条边只建一个 1-细胞：边界是无序集合 {src, tgt}，正反两个方向的细胞
        # 边界完全相同，旧实现为无向边再加一条反向细胞，相当于每条边变成二重边，
        # 每对凭空多出一个 1-环（三角形算出 β_1=4 而非 1）。方向记在属性里。
        for i, (src, tgt) in enumerate(edges):
            edge_id = f"e{i}_{src}->{tgt}"
            gg.add_cell(1, edge_id, boundary_cells={src, tgt},
                        attributes={'source': src, 'target': tgt, 'directed': directed})
        
        return gg
    
    @classmethod
    def from_knowledge_triples(cls, triples: List[Tuple[str, str, str]]):
        """
        从知识三元组构建
        
        Args:
            triples: [(entity1, relation, entity2), ...]
        """
        gg = cls(max_dimension=2)
        
        entities = set()
        relations = set()
        
        # 收集实体和关系
        for e1, rel, e2 in triples:
            entities.add(e1)
            entities.add(e2)
            relations.add(rel)
        
        # 添加0-细胞 (实体)
        for entity in entities:
            gg.add_cell(0, f"entity:{entity}")
        
        # 添加1-细胞 (关系边)
        for i, (e1, rel, e2) in enumerate(triples):
            edge_id = f"rel{i}:{e1}-{rel}-{e2}"
            gg.add_cell(
                1,
                edge_id,
                boundary_cells={f"entity:{e1}", f"entity:{e2}"},
                attributes={'relation': rel}
            )
        
        # 添加2-细胞 (事件/事实)
        # 边界必须闭合：单条关系边 e1→e2 的端点不相消。为每个三元组建逆边 e2→e1
        # (逆读法 (e2, rel⁻¹, e1))，事实以 正向边 - 逆边 为边界（二边形圆盘）。
        # 不新增 0-细胞，同伦型不变，Betti 数反映实体关系图本身。
        for i, (e1, rel, e2) in enumerate(triples):
            edge_id = f"rel{i}:{e1}-{rel}-{e2}"
            inv_id = f"inv{i}:{e2}-{rel}⁻¹-{e1}"
            gg.add_cell(
                1,
                inv_id,
                boundary_cells={f"entity:{e1}", f"entity:{e2}"},
                attributes={'relation': f"{rel}⁻¹", 'inverse_of': edge_id}
            )
            fact_id = f"fact{i}:({e1},{rel},{e2})"
            gg.add_cell(2, fact_id, boundary_cells={edge_id, inv_id})
        
        return gg


if __name__ == "__main__":
    # 测试代码
    logging.basicConfig(level=logging.INFO)
    
    print("=== 测试1: 构建简单图 ===")
    edges = [("A", "B"), ("B", "C"), ("C", "A")]
    gg = GeneralizedGraph.from_edge_list(edges)
    print(gg.summary())
    
    print("\n=== 测试2: 知识图谱 ===")
    triples = [
        ("爱因斯坦", "提出", "相对论"),
        ("相对论", "属于", "物理学"),
        ("爱因斯坦", "获得", "诺贝尔奖")
    ]
    kg = GeneralizedGraph.from_knowledge_triples(triples)
    print(kg.summary())
    
    print("\n=== 测试3: 计算关联矩阵 ===")
    B1 = kg.compute_incidence_matrix(1)
    print(f"B_1 shape: {B1.shape}")
    print(f"B_1 非零元素: {B1.nnz}")
