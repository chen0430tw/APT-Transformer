"""
Hodge-Laplacian 谱分析模块
实现泛图的谱特征计算和拓扑分析

核心公式:
L_p = d_{p-1} δ_{p-1} + δ_p d_p

其中:
- d_p: 外微分算子 (exterior derivative)
- δ_p: 余微分算子 (codifferential)
- L_p: p阶 Hodge-Laplacian
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from typing import Dict, List, Tuple, Optional
import logging

from .generalized_graph import GeneralizedGraph

logger = logging.getLogger(__name__)


class HodgeLaplacian:
    """
    Hodge-Laplacian 计算器
    
    提供:
    - 外微分和余微分算子
    - 各维度Laplacian矩阵
    - 谱分解 (特征值/特征向量)
    - Betti数计算 (拓扑不变量)
    - Hodge分解
    """
    
    def __init__(self, gg: GeneralizedGraph):
        """
        Args:
            gg: 泛图对象
        """
        self.gg = gg
        
        # Laplacian缓存 {dimension: L_p}
        self.laplacians: Dict[int, sp.spmatrix] = {}
        
        # 谱缓存 {(dimension, k, which): (eigenvalues, eigenvectors)}
        self.spectra: Dict[Tuple[int, int, str], Tuple[np.ndarray, np.ndarray]] = {}
        
        # Betti数缓存
        self.betti_numbers: Optional[List[int]] = None
    
    # ==================== 基础算子 ====================
    
    def exterior_derivative(self, dimension: int) -> sp.spmatrix:
        """
        外微分算子 d_p: C^p -> C^{p+1}
        
        d_p = B_{p+1}^T (转置关联矩阵)
        
        Args:
            dimension: 维度p
        
        Returns:
            稀疏矩阵
        """
        if dimension >= self.gg.max_dimension:
            # 最高维没有外微分
            n = len(self.gg.get_all_cell_ids(dimension))
            return sp.csr_matrix((0, n))
        
        B_p1 = self.gg.compute_incidence_matrix(dimension + 1)
        d_p = B_p1.T  # 转置
        
        logger.debug(f"外微分 d_{dimension}: shape={d_p.shape}")
        return d_p
    
    def codifferential(self, dimension: int) -> sp.spmatrix:
        """
        余微分算子 δ_p: C^{p+1} -> C^p，δ_p = d_p^T = B_{p+1}

        约定：δ_p 是 d_p 的伴随（同下标），这样 README 中的
            L_p = d_{p-1} δ_{p-1} + δ_p d_p
        两项都是 C^p -> C^p：
            d_{p-1} δ_{p-1} = B_p^T B_p,   δ_p d_p = B_{p+1} B_{p+1}^T
        Hodge 分解 x = d_{p-1}α + δ_p β + h 中 δ_p β 也落在 C^p。
        （旧实现返回 B_p，即 δ_{p-1}，下标错一位导致上面两处矩阵乘法维度不匹配。）

        Args:
            dimension: 维度p

        Returns:
            稀疏矩阵, shape = (|I_p|, |I_{p+1}|)
        """
        if dimension >= self.gg.max_dimension:
            # 最高维没有 (p+1)-细胞，余微分为空映射
            n = len(self.gg.get_all_cell_ids(dimension))
            return sp.csr_matrix((n, 0))

        delta_p = self.gg.compute_incidence_matrix(dimension + 1)

        logger.debug(f"余微分 δ_{dimension}: shape={delta_p.shape}")
        return delta_p
    
    # ==================== Hodge-Laplacian ====================
    
    def compute_laplacian(
        self,
        dimension: int,
        use_weights: bool = True,
        normalize: bool = False
    ) -> sp.spmatrix:
        """
        计算p阶 Hodge-Laplacian
        
        L_p = d_{p-1} δ_{p-1} + δ_p d_p
        
        Args:
            dimension: 维度p
            use_weights: 是否使用细胞权重
            normalize: 是否归一化
        
        Returns:
            L_p 矩阵 (对称稀疏矩阵)
        """
        if dimension in self.laplacians:
            return self.laplacians[dimension]
        
        logger.info(f"计算 L_{dimension} Hodge-Laplacian...")
        
        # 第一项: d_{p-1} δ_{p-1}  (= B_p^T B_p)
        if dimension > 0:
            d_pm1 = self.exterior_derivative(dimension - 1)
            delta_pm1 = self.codifferential(dimension - 1)
            term1 = d_pm1 @ delta_pm1
        else:
            n = len(self.gg.get_all_cell_ids(0))
            term1 = sp.csr_matrix((n, n))
        
        # 第二项: δ_p d_p  (= B_{p+1} B_{p+1}^T)
        if dimension < self.gg.max_dimension:
            delta_p = self.codifferential(dimension)
            d_p = self.exterior_derivative(dimension)
            term2 = delta_p @ d_p
        else:
            n = len(self.gg.get_all_cell_ids(dimension))
            term2 = sp.csr_matrix((n, n))
        
        # 组合
        L_p = term1 + term2
        
        # 应用权重
        if use_weights:
            weights = self._get_weight_vector(dimension)
            W = sp.diags(weights)
            L_p = W @ L_p @ W
        
        # 归一化 (类似规范化拉普拉斯)
        if normalize:
            degrees = np.array(L_p.sum(axis=1)).flatten()
            degrees[degrees == 0] = 1  # 避免除零
            D_inv_sqrt = sp.diags(1.0 / np.sqrt(degrees))
            L_p = D_inv_sqrt @ L_p @ D_inv_sqrt
        
        # 确保对称性 (数值稳定)
        L_p = 0.5 * (L_p + L_p.T)
        
        self.laplacians[dimension] = L_p
        
        logger.info(f"L_{dimension} 计算完成: shape={L_p.shape}, nnz={L_p.nnz}")
        
        return L_p
    
    def _get_weight_vector(self, dimension: int) -> np.ndarray:
        """获取权重向量"""
        cell_ids = self.gg.get_all_cell_ids(dimension)
        weights = np.array([
            self.gg.get_cell(dimension, cid).weight
            for cid in cell_ids
        ])
        return weights
    
    # ==================== 谱分解 ====================
    
    def compute_spectrum(
        self,
        dimension: int,
        k: Optional[int] = None,
        which: str = 'SM'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算L_p的谱 (特征值和特征向量)
        
        Args:
            dimension: 维度p
            k: 计算前k个特征值 (None=前20个；上限 n-1)
            which: 'SM'(最小) 'LM'(最大) 'SA'(代数最小)
        
        Returns:
            (eigenvalues, eigenvectors)
            eigenvalues: shape (k,)
            eigenvectors: shape (n, k)
        """
        L_p = self.compute_laplacian(dimension)
        n = L_p.shape[0]

        if n == 0:
            return np.array([]), np.array([]).reshape(0, 0)

        # 自动选择k
        # 上限保持 n-1（旧实现的语义）：_query_spectral 用最小 k 个特征向量做低通投影，
        # k=n 时是完整基，投影等于恒等映射，查询只返回查询节点自身
        if k is None:
            k = 20  # 默认计算前20个
        k = max(1, min(k, n - 1)) if n > 1 else 1

        # 缓存键包含 k 和 which：旧实现只按维度缓存，先请求 k=10 后再请求 k=15
        # 拿到的仍是 10 个特征值
        cache_key = (dimension, k, which)
        if cache_key in self.spectra:
            return self.spectra[cache_key]

        logger.info(f"计算 L_{dimension} 的谱: k={k}, which={which}")

        L64 = sp.csr_matrix(L_p, dtype=np.float64)
        if which in ('SM', 'SA'):
            eigenvalues, eigenvectors = self._smallest_eigs(L64, k)
        elif which == 'LM':
            if n <= 2000:
                ev, V = np.linalg.eigh(L64.toarray())
                eigenvalues, eigenvectors = ev[-k:], V[:, -k:]
            else:
                eigenvalues, eigenvectors = spla.eigsh(L64, k=min(k, n - 1), which='LM')
        else:
            raise ValueError(f"不支持的 which={which!r}，可选 'SM' / 'SA' / 'LM'")

        # 排序 (从小到大)
        idx = np.argsort(eigenvalues)
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        self.spectra[cache_key] = (eigenvalues, eigenvectors)

        logger.info(
            f"谱计算完成: "
            f"λ_min={eigenvalues[0]:.6f}, "
            f"λ_max={eigenvalues[-1]:.6f}"
        )

        return eigenvalues, eigenvectors

    # 稠密求解的块大小上限: n=4000 时 eigh 约 4s / 122MB（实测），再大改用迭代法
    DENSE_LIMIT = 4000

    @staticmethod
    def _block_smallest(block: sp.spmatrix, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        单个连通块（对称半正定）的最小 min(k, m) 个特征对。

        - m ≤ DENSE_LIMIT: 稠密 eigh，精确
        - 更大: shift-invert + LOBPCG，即对 (L-σI)^{-1}（σ<0，splu 分解）用块方法求最大特征值。
          实测两类困难矩阵各自只有一种迭代法能处理:
            * 知识图 L_1 主块（2995 阶，特征值 1 有上千重）: shift-invert ARPACK 58s 仍不收敛，
              LOBPCG 2.3s 收敛（块方法不受重特征值影响）
            * 3000 节点路径图（最小特征值间距 ~1e-6）: LOBPCG 500 步 46s 仍未达精度，
              shift-invert 0.08s
          两者组合在这两类上分别 5.2s / 0.8s，误差 < 1e-14；20000 节点路径图 22s。
          未收敛时给出明确警告（返回的是当前最优估计）。
        """
        m = block.shape[0]
        kb = min(k, m)
        if m <= HodgeLaplacian.DENSE_LIMIT:
            ev, V = np.linalg.eigh(block.toarray())
            return ev[:kb], V[:, :kb]

        import warnings
        block = sp.csc_matrix(block, dtype=np.float64)
        sigma = -1e-3 * max(1.0, float(np.abs(block.diagonal()).max()))
        lu = spla.splu((block - sigma * sp.identity(m, format='csc')).tocsc())
        op = spla.LinearOperator((m, m), matvec=lu.solve, matmat=lu.solve, dtype=np.float64)
        X = np.random.default_rng(0).standard_normal((m, kb + 5))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')  # 收敛性由下面的残差检查判断
            mu, V = spla.lobpcg(op, X, largest=True, tol=1e-10, maxiter=300)
        lam = sigma + 1.0 / mu
        order = np.argsort(lam)[:kb]
        lam, V = lam[order], V[:, order]

        residual = float(np.abs(block @ V - V * lam).max())
        if residual > 1e-6 * max(1.0, abs(sigma) * 1e3):
            logger.warning(
                f"{m} 阶块的特征值迭代未完全收敛 (残差 {residual:.1e})，"
                f"返回当前最优估计"
            )
        return lam, V

    @staticmethod
    def _smallest_eigs(L: sp.csr_matrix, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        对称半正定稀疏矩阵的最小 k 个特征对。

        L 按非零结构分块对角化（连通分量），每块独立求最小 min(k, 块大小) 个特征对，
        再全局取最小 k 个（块对角矩阵的谱 = 各块谱的并，特征向量零填充到全局）。

        直接对整矩阵调用 ARPACK 在本模块的 Laplacian 上会卡死: 知识三元组图的 L_2
        恰为单位阵、L_1 有上千重特征值 1，Krylov 子空间退化，ARPACK 反复重启
        （which='SM' 时 30001 次迭代不收敛）。
        分块后这类矩阵多变成 1×1 / 小块；单块求解见 _block_smallest。
        """
        from scipy.sparse.csgraph import connected_components

        n = L.shape[0]
        n_comp, labels = connected_components(L, directed=False)
        order = np.argsort(labels, kind='stable')
        bounds = np.searchsorted(labels[order], np.arange(n_comp + 1))
        sizes = np.diff(bounds)
        diag = L.diagonal()

        # 候选特征对: (特征值数组, 行索引, 局部特征向量矩阵 或 None 表示 1×1 块)
        # 1×1 块的特征值即对角元，特征向量为单位向量，统一向量化处理
        single_rows = order[bounds[:-1][sizes == 1]]
        vals_list = [diag[single_rows]]
        blocks: List[Tuple[np.ndarray, Optional[np.ndarray]]] = [(single_rows, None)]

        for c in np.nonzero(sizes > 1)[0]:
            idx = order[bounds[c]:bounds[c + 1]]
            m = len(idx)
            ev, V = HodgeLaplacian._block_smallest(L[idx][:, idx], k)
            vals_list.append(ev)
            blocks.append((idx, V))

        # 全局取最小 k 个
        all_vals = np.concatenate(vals_list)
        owner = np.concatenate([np.full(len(v), i) for i, v in enumerate(vals_list)])
        local = np.concatenate([np.arange(len(v)) for v in vals_list])
        pick = np.argsort(all_vals, kind='stable')[:k]

        eigenvalues = all_vals[pick]
        eigenvectors = np.zeros((n, len(pick)))
        for j, (o, l) in enumerate(zip(owner[pick], local[pick])):
            rows, V = blocks[o]
            if V is None:
                eigenvectors[rows[l], j] = 1.0
            else:
                eigenvectors[rows, j] = V[:, l]
        return eigenvalues, eigenvectors

    def get_smallest_nonzero_eigenvalue(
        self,
        dimension: int,
        tol: float = 1e-8
    ) -> float:
        """
        获取最小非零特征值 λ_1(L_p)
        
        对于L_0: λ_1 衡量图的连通性 (Cheeger常数)
        
        Args:
            dimension: 维度p
            tol: 零阈值
        
        Returns:
            λ_1 (最小非零特征值)
        """
        eigenvalues, _ = self.compute_spectrum(dimension, k=10)
        
        # 找第一个非零特征值
        nonzero = eigenvalues[eigenvalues > tol]
        
        if len(nonzero) == 0:
            logger.warning(f"L_{dimension} 没有非零特征值")
            return 0.0
        
        return float(nonzero[0])
    
    def get_spectral_gap(self, dimension: int) -> float:
        """
        计算谱间隙 λ_2 - λ_1
        
        谱间隙越大 -> 系统越稳定
        """
        eigenvalues, _ = self.compute_spectrum(dimension, k=15)
        
        if len(eigenvalues) < 2:
            return 0.0
        
        # 过滤零特征值
        nonzero = eigenvalues[eigenvalues > 1e-8]
        
        if len(nonzero) < 2:
            return 0.0
        
        return float(nonzero[1] - nonzero[0])
    
    # ==================== Betti数 (拓扑不变量) ====================
    
    def combinatorial_laplacian(self, dimension: int) -> sp.csr_matrix:
        """
        不加权的组合 Hodge-Laplacian: L_p = B_p^T B_p + B_{p+1} B_{p+1}^T
        
        与 compute_laplacian(use_weights=False) 相同，但不进缓存
        （laplacians 缓存的是加权版本，供谱推理使用）。Betti 数是拓扑不变量，
        应与细胞权重无关，所以基于这个矩阵计算。
        """
        n = len(self.gg.get_all_cell_ids(dimension))
        L = sp.csr_matrix((n, n))
        if dimension > 0:
            B_p = self.gg.compute_incidence_matrix(dimension)
            L = L + B_p.T @ B_p
        if dimension < self.gg.max_dimension:
            B_p1 = self.gg.compute_incidence_matrix(dimension + 1)
            L = L + B_p1 @ B_p1.T
        L = sp.csr_matrix(L, dtype=np.float64)
        L.eliminate_zeros()
        return L
    
    @staticmethod
    def _kernel_dim(L: sp.csr_matrix, tol: float, is_graph_laplacian: bool = False,
                    max_k: int = 512) -> int:
        """
        精确计算对称半正定稀疏矩阵的零空间维数。
        
        L 按非零结构分块对角化（连通分量），逐块计算:
        - 1×1 块: 对角元为 0 则贡献 1
        - 连通图的 Laplacian (D-A) 块: 零空间恰为常向量，贡献 1
        - 其余块 ≤ DENSE_LIMIT: 稠密 eigvalsh，数相对阈值以下的特征值
        - 更大的块: _block_smallest 逐步加大 k 直到出现非零特征值；
          零空间超过 max_k 维时给出警告并返回下界
        """
        from scipy.sparse.csgraph import connected_components
        
        n = L.shape[0]
        if n == 0:
            return 0
        n_comp, labels = connected_components(L, directed=False)
        order = np.argsort(labels, kind='stable')
        bounds = np.searchsorted(labels[order], np.arange(n_comp + 1))
        diag = L.diagonal()
        
        kernel = 0
        for c in range(n_comp):
            idx = order[bounds[c]:bounds[c + 1]]
            m = len(idx)
            if m == 1:
                kernel += int(abs(diag[idx[0]]) <= tol)
                continue
            if is_graph_laplacian:
                kernel += 1
                continue
            block = L[idx][:, idx]
            scale = max(1.0, float(np.abs(block.diagonal()).max()))
            if m <= HodgeLaplacian.DENSE_LIMIT:
                ev = np.linalg.eigvalsh(block.toarray())
                kernel += int(np.sum(ev <= tol * scale))
                continue
            # 大块: 逐步加大 k，直到求出的最小 k 个特征值里出现非零值
            k = 16
            while True:
                ev, _ = HodgeLaplacian._block_smallest(block, k)
                z = int(np.sum(ev <= tol * scale))
                if z < len(ev) or len(ev) == m:
                    kernel += z
                    break
                if k >= max_k:
                    logger.warning(
                        f"{m} 阶块的零空间维数 ≥ {z}，超过计算上限 {max_k}，"
                        f"按 {z} 计入（Betti 数为下界）"
                    )
                    kernel += z
                    break
                k = min(k * 2, max_k)
        return kernel
    
    def compute_betti_numbers(self, tol: float = 1e-6) -> List[int]:
        """
        计算各维度Betti数 β_p
        
        β_p = dim(ker L_p) = 第p个Betti数（L_p 为不加权组合 Laplacian）
        
        物理意义:
        - β_0: 连通分支数
        - β_1: 独立环的数量 (循环数)
        - β_2: 空腔数量 (孔洞)
        - β_p: p维"洞"的数量
        
        注意: 只有 ∂∘∂=0（边界闭合）时 dim ker L_p 才等于同调群维数；
        compute_incidence_matrix 会对不闭合的细胞给出警告。
        
        Returns:
            [β_0, β_1, ..., β_P]
        """
        if self.betti_numbers is not None:
            return self.betti_numbers
        
        logger.info("计算Betti数...")
        
        betti_numbers = []

        # 所有 1-细胞都是普通边（≤2 个端点）时 B_1 是定向图的关联矩阵
        plain_edges = self.gg.max_dimension >= 1 and all(
            len(self.gg.get_cell(1, cid).boundary) <= 2
            for cid in self.gg.get_all_cell_ids(1)
        )
        no_2_cells = self.gg.max_dimension < 2 or len(self.gg.get_all_cell_ids(2)) == 0

        for p in range(self.gg.max_dimension + 1):
            if p == 1 and plain_edges and no_2_cells:
                # 普通图: L_1 = B_1^T B_1，β_1 = |E| - rank(B_1) = |E| - |V| + β_0（圈秩，精确）。
                # 这个零空间往往很大（随机图 3000 边时 β_1=1532），特征分解计数代价高
                n_edges = len(self.gg.get_all_cell_ids(1))
                n_nodes = len(self.gg.get_all_cell_ids(0))
                beta_p = n_edges - n_nodes + betti_numbers[0]
                betti_numbers.append(int(beta_p))
                logger.info(f"β_{p} = {beta_p}")
                continue

            L_p = self.combinatorial_laplacian(p)

            # L_0 在普通图时是图 Laplacian D-A，每个连通分量零空间恰为 1 维，无需特征分解
            is_graph_lap = (p == 0 and plain_edges)

            beta_p = self._kernel_dim(L_p, tol, is_graph_laplacian=is_graph_lap)
            betti_numbers.append(int(beta_p))
            logger.info(f"β_{p} = {beta_p}")
        
        self.betti_numbers = betti_numbers
        return betti_numbers
    
    def euler_characteristic(self) -> int:
        """
        计算欧拉示性数 χ
        
        χ = Σ (-1)^p * num_p-cells = Σ (-1)^p * β_p
        
        拓扑不变量
        """
        betti_nums = self.compute_betti_numbers()
        
        chi = sum(
            (-1) ** p * beta
            for p, beta in enumerate(betti_nums)
        )
        
        return chi
    
    # ==================== Hodge分解 ====================
    
    def hodge_decomposition(
        self,
        dimension: int,
        signal: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Hodge分解: x = gradient + curl + harmonic
        
        x^{(p)} = d_{p-1}α + δ_p β + h
        
        其中:
        - gradient (势流): 梯度部分
        - curl (旋度): 余梯度部分  
        - harmonic: 调和部分 (ker L_p)
        
        Args:
            dimension: 维度p
            signal: 信号 x ∈ R^{|I_p|}
        
        Returns:
            (gradient, curl, harmonic)
        """
        logger.info(f"Hodge分解 (dim={dimension})")
        
        # 获取算子
        # d_{p-1}: C^{p-1} -> C^p, shape (|I_p|, |I_{p-1}|)
        # δ_p    : C^{p+1} -> C^p, shape (|I_p|, |I_{p+1}|)
        d_pm1 = self.exterior_derivative(dimension - 1) if dimension > 0 else None
        delta_p = self.codifferential(dimension)
        
        def _project(A, x):
            """x 在 im(A) 上的正交投影: A·argmin_y ||A y - x||"""
            if A is None or A.shape[1] == 0 or A.nnz == 0:
                return np.zeros_like(x)
            y = spla.lsqr(A.astype(np.float64), x, atol=1e-12, btol=1e-12)[0]
            return A @ y
        
        # Hodge 定理（∂∘∂=0 时）: C^p = im d_{p-1} ⊕ im δ_p ⊕ ker L_p，三者正交
        # 因此梯度/旋度部分分别是 x 在 im d_{p-1}、im δ_p 上的正交投影，
        # 调和部分是余量（落在 ker L_p）。
        gradient = _project(d_pm1, signal)
        curl = _project(delta_p, signal)
        harmonic = signal - gradient - curl
        
        # 验证: 调和部分应在 ker L_p（不加权的组合 Laplacian），且与另两部分正交；
        # 若 ∂∘∂≠0（存在边界不闭合的细胞），此处残差会明显非零
        L_comb = sp.csr_matrix((len(signal), len(signal)))
        if d_pm1 is not None and d_pm1.shape[1] > 0:
            L_comb = L_comb + d_pm1 @ d_pm1.T
        if delta_p.shape[1] > 0:
            L_comb = L_comb + delta_p @ delta_p.T
        harmonic_residual = float(np.linalg.norm(L_comb @ harmonic))
        logger.info(f"Hodge分解: ||L_p·harmonic|| = {harmonic_residual:.2e}")
        
        return gradient, curl, harmonic
    
    # ==================== 工具方法 ====================
    
    def get_topology_summary(self) -> Dict:
        """获取拓扑摘要"""
        betti_nums = self.compute_betti_numbers()
        
        summary = {
            'betti_numbers': betti_nums,
            'euler_characteristic': self.euler_characteristic(),
            'spectral_gaps': [],
            'smallest_nonzero_eigenvalues': []
        }
        
        for p in range(self.gg.max_dimension + 1):
            try:
                gap = self.get_spectral_gap(p)
                lambda_1 = self.get_smallest_nonzero_eigenvalue(p)
                summary['spectral_gaps'].append(gap)
                summary['smallest_nonzero_eigenvalues'].append(lambda_1)
            except:
                summary['spectral_gaps'].append(0.0)
                summary['smallest_nonzero_eigenvalues'].append(0.0)
        
        return summary
    
    def print_topology_report(self):
        """打印拓扑报告"""
        summary = self.get_topology_summary()
        
        print("=" * 60)
        print("拓扑分析报告")
        print("=" * 60)
        
        print(f"\n欧拉示性数 χ = {summary['euler_characteristic']}")
        
        print("\nBetti数 (拓扑孔洞):")
        for p, beta in enumerate(summary['betti_numbers']):
            desc = {
                0: "连通分支",
                1: "独立环",
                2: "空腔",
                3: "高维孔洞"
            }.get(p, f"{p}维孔洞")
            print(f"  β_{p} = {beta:3d}  ({desc})")
        
        print("\n谱特征:")
        for p in range(len(summary['spectral_gaps'])):
            gap = summary['spectral_gaps'][p]
            lambda_1 = summary['smallest_nonzero_eigenvalues'][p]
            print(f"  L_{p}: λ_1={lambda_1:.6f}, gap={gap:.6f}")
        
        print("=" * 60)


if __name__ == "__main__":
    # 测试代码
    logging.basicConfig(level=logging.INFO)
    
    from generalized_graph import GeneralizedGraph
    
    print("=== 测试: Hodge-Laplacian ===")
    
    # 构建简单图: 三角形 + 一个孤立点
    edges = [("A", "B"), ("B", "C"), ("C", "A")]
    gg = GeneralizedGraph.from_edge_list(edges)
    gg.add_cell(0, "D")  # 孤立点
    
    hodge = HodgeLaplacian(gg)
    hodge.print_topology_report()
