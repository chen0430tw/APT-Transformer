"""
图脑 (Graph Brain) - 动态认知拓扑系统
基于非平衡态统计物理学的AI认知建模

核心机制:
1. 认知自由能最小化: F = U - T·S
2. 动力学演化: dP/dt = -∇F + 驱动
3. 拓扑相变 (CPHL): 结构重组

作者: chen0430tw
理论基础: 泛图分析 (GGA) + 复杂系统自组织
"""

import numpy as np
import scipy.sparse as sp
from typing import Dict, List, Tuple, Optional, Callable
import logging
from contextlib import contextmanager
from dataclasses import dataclass, field

from .generalized_graph import GeneralizedGraph
from .hodge_laplacian import HodgeLaplacian

logger = logging.getLogger(__name__)


@dataclass
class GraphBrainState:
    """图脑状态快照"""
    timestamp: float
    potentials: Dict[int, np.ndarray]  # {dimension: P(t)}
    weights: Dict[int, np.ndarray]  # {dimension: W(t)}
    free_energy: float
    structural_tension: float
    structural_entropy: float
    
    def copy(self):
        """深拷贝"""
        return GraphBrainState(
            timestamp=self.timestamp,
            potentials={d: p.copy() for d, p in self.potentials.items()},
            weights={d: w.copy() for d, w in self.weights.items()},
            free_energy=self.free_energy,
            structural_tension=self.structural_tension,
            structural_entropy=self.structural_entropy
        )


class GraphBrainEngine:
    """
    图脑动力学引擎
    
    实现:
    - 认知自由能计算
    - 状态演化 (势能+权重)
    - 拓扑相变检测
    - Hebb学习
    - 吸引子形成
    """
    
    def __init__(
        self,
        gg: GeneralizedGraph,
        T_cog: float = 1.0,
        tau_p: float = 1.0,
        tau_w: float = 10.0,
        gamma: float = 0.1,
        eta: float = 0.01,
        huber_scale: float = 2.0
    ):
        """
        Args:
            gg: 泛图对象
            T_cog: 认知温度 (探索vs固化)
            tau_p: 势能弛豫时间
            tau_w: 权重弛豫时间
            gamma: 自由能梯度系数
            eta: Hebb学习率
            huber_scale: 张力项 |P_i - mean(B_i)| 的 Huber 平滑宽度，
                δ_p = huber_scale / n_p（n_p = p 维细胞数，即归一化势能的平均值）
                实测邻居命中率（basic_usage / 随机 200 实体图）: 0.5→52%/100%,
                1→94%/100%, 2→100%/100%, ≥3 时 basic_usage 预演化不再触发 CPHL 相变
        """
        self.gg = gg
        self.hodge = HodgeLaplacian(gg)
        
        # 超参数
        self.T_cog = T_cog
        self.tau_p = tau_p
        self.tau_w = tau_w
        self.gamma = gamma
        self.eta = eta
        self.huber_scale = huber_scale

        # 拓扑结构索引（边界对、邻接矩阵），图结构变化时自动重建
        self._struct_sig = None
        self._ensure_structure()

        # 初始化状态
        self.state = self._initialize_state()
        
        # 历史记录
        self.history: List[GraphBrainState] = [self.state.copy()]
        
        # 相变检测（相对阈值）: |ΔF| > cphl_ratio × (此前 |ΔF| 的指数滑动平均)
        # 且 |ΔF| > cphl_min_rel × max(|F|, 1)。
        # 原先是绝对阈值 |ΔF| > 0.1，而 F 的量级随图规模变化：
        # 5 实体小图从初始化弛豫开始 |ΔF| 最大只有 0.004，永远触发不了；
        # 3000 三元组图第 1 步 |ΔF|=29。basic_usage / 随机图的"相变"其实来自
        # 显式 Euler 的二周期振荡（稳态 |ΔF| 中位数 0.12~0.29，正负号每步翻转），是误报。
        # 改为检测相对近期涨落的突变，与图规模无关。
        self.cphl_ratio = 10.0
        self.cphl_min_rel = 1e-3
        self.cphl_ema_alpha = 0.3
        self._dF_scale = None  # |ΔF| 的指数滑动平均；首步只初始化不判定
        # 不应期: 相变本身(softmax 锐化)会把 F 推高 0.4~0.7，随后的弛豫步
        # |ΔF| 也会超阈值，若立即再触发就形成"锐化→弛豫→再锐化"的自激循环，
        # 势能塌缩到单点(实测 20 步触发 20 次, P_max 0.45→0.94)。
        # 相变后至少等一个势能弛豫时间 tau_p 再允许下一次相变。
        self.cphl_refractory = tau_p
        self._last_transition_time = -np.inf
        self.num_phase_transitions = 0
        
        logger.info(f"图脑初始化: T_cog={T_cog}, tau_p={tau_p}, tau_w={tau_w}")
    
    def _cell_ids(self, p: int) -> List[str]:
        """
        参与动力学的 p 维细胞 ID（顺序即状态数组下标）。
        
        排除带 'inverse_of' 属性的逆关系边：它们只为让事实 2-细胞边界闭合（拓扑层需要），
        与正向边端点相同、不携带新知识。若计入，能量 U 中每条关系的项会被计两次，
        相当于把所有关系权重翻倍，改变 0 维势能的演化。
        """
        return [
            cid for cid in self.gg.get_all_cell_ids(p)
            if 'inverse_of' not in self.gg.get_cell(p, cid).attributes
        ]
    
    def _initialize_state(self) -> GraphBrainState:
        """初始化图脑状态"""
        potentials = {}
        weights = {}
        
        for p in range(self.gg.max_dimension + 1):
            n = len(self._cell_ids(p))
            
            # 初始势能: 均匀分布 + 小扰动
            potentials[p] = np.ones(n) / n + 0.01 * np.random.randn(n)
            potentials[p] = np.maximum(potentials[p], 0)  # 非负
            
            # 初始权重: 细胞权重
            cell_ids = self._cell_ids(p)
            weights[p] = np.array([
                self.gg.get_cell(p, cid).weight
                for cid in cell_ids
            ])
        
        F, U, S = self._compute_free_energy(potentials, weights)
        
        return GraphBrainState(
            timestamp=0.0,
            potentials=potentials,
            weights=weights,
            free_energy=F,
            structural_tension=U,
            structural_entropy=S
        )
    
    # ==================== 拓扑结构索引 ====================

    def _structure_signature(self) -> tuple:
        """图结构指纹：各维细胞 ID 顺序 + 各细胞边界（ID 顺序决定数组下标）"""
        return tuple(
            tuple(
                (cid, frozenset(self.gg.get_cell(p, cid).boundary))
                for cid in self._cell_ids(p)
            )
            for p in range(self.gg.max_dimension + 1)
        )

    def _ensure_structure(self):
        """
        预计算向量化所需的索引，替代原先每次查询都做的 list.index / 全表扫描:

        _bnd[p] = (owner, bidx, k):  p 维细胞 owner[t] 的第 t 个边界对指向
                                     (p-1) 维下标 bidx[t]；k[i] = 细胞 i 的有效边界数
                                     （只计在 p-1 维中存在的边界，与原 try/index 语义一致）
        _adj[p], _deg[p]:            同维邻接（共享至少一个边界细胞，不含自身），
                                     与 GeneralizedGraph.get_neighbors 语义一致（0 维为共享边的上邻接）
        """
        sig = self._structure_signature()
        if sig == self._struct_sig:
            return
        D = self.gg.max_dimension
        ids = [self._cell_ids(p) for p in range(D + 1)]
        idx = [{cid: i for i, cid in enumerate(lst)} for lst in ids]

        self._bnd = {}
        self._adj = {}
        self._deg = {}
        for p in range(D + 1):
            n = len(ids[p])
            owner, bidx = [], []
            raw_owner, raw_col, col_of = [], [], {}
            if p >= 1:
                for i, cid in enumerate(ids[p]):
                    for b_id in self.gg.get_cell(p, cid).boundary:
                        j = idx[p - 1].get(b_id)
                        if j is not None:
                            owner.append(i)
                            bidx.append(j)
                        # 邻接按原始边界 ID 计（get_coboundary 不检查边界是否存在）
                        raw_owner.append(i)
                        raw_col.append(col_of.setdefault(b_id, len(col_of)))
            owner = np.asarray(owner, dtype=np.int64)
            bidx = np.asarray(bidx, dtype=np.int64)
            k = np.bincount(owner, minlength=n).astype(np.float64)
            self._bnd[p] = (owner, bidx, k)

            if p >= 1 and raw_owner:
                M = sp.csr_matrix(
                    (np.ones(len(raw_owner)), (raw_owner, raw_col)),
                    shape=(n, len(col_of)),
                )
                A = (M @ M.T).tocsr()
                A.data[:] = 1.0
                A.setdiag(0)
                A.eliminate_zeros()
            else:
                A = sp.csr_matrix((n, n))
            self._adj[p] = A
            self._deg[p] = np.asarray(A.sum(axis=1)).ravel()

        # 0 维没有边界，"共享边界"的下邻接为空，扩散项恒为 0：查询激活无法从实体
        # 传到相邻实体。0 维改用上邻接（共享一条 1-细胞，即 Hodge L_0 = B_1 B_1^T
        # 的非对角结构 = 图 Laplacian 的邻接）。逆边已由 _cell_ids 排除，平行关系按 1 计。
        if D >= 1 and len(ids[0]) > 0:
            owner1, bidx1, _ = self._bnd[1]
            if len(owner1):
                M0 = sp.csr_matrix(
                    (np.ones(len(owner1)), (bidx1, owner1)),
                    shape=(len(ids[0]), len(ids[1])),
                )
                A0 = (M0 @ M0.T).tocsr()
                A0.data[:] = 1.0
                A0.setdiag(0)
                A0.eliminate_zeros()
                self._adj[0] = A0
                self._deg[0] = np.asarray(A0.sum(axis=1)).ravel()

        self._struct_sig = sig

    def _boundary_stats(self, p: int, potentials: Dict[int, np.ndarray]):
        """
        p 维细胞的边界势能统计（向量化）。
        Returns: (has, mean, dev, var)
            has[i]  : 细胞 i 是否有有效边界
            mean[i] : 边界势能均值；dev[t] = P_b - mean(owner)；var[i] = 总体方差（同 np.var）
        """
        owner, bidx, k = self._bnd[p]
        n = len(k)
        has = k > 0
        k_safe = np.maximum(k, 1.0)
        Pb = potentials[p - 1][bidx]
        mean = np.bincount(owner, weights=Pb, minlength=n) / k_safe
        dev = Pb - mean[owner]
        var = np.bincount(owner, weights=dev * dev, minlength=n) / k_safe
        return has, mean, dev, var

    # ==================== 自由能计算 ====================

    @staticmethod
    def _huber(d: np.ndarray, delta: float) -> np.ndarray:
        """Huber 函数 h_δ(d): |d|≤δ 时 d²/(2δ)，否则 |d| - δ/2（C¹ 连续，δ→0 退化为 |d|）"""
        a = np.abs(d)
        return np.where(a <= delta, d * d / (2.0 * delta), a - 0.5 * delta)

    @staticmethod
    def _huber_grad(d: np.ndarray, delta: float) -> np.ndarray:
        """h_δ'(d) = clip(d/δ, -1, 1)"""
        return np.clip(d / delta, -1.0, 1.0)

    def _compute_free_energy(
        self,
        potentials: Dict[int, np.ndarray],
        weights: Dict[int, np.ndarray]
    ) -> Tuple[float, float, float]:
        """
        计算认知自由能
        
        F = U - T_cog * S
        
        其中:
        U = Σ w_e * Φ(e, P)  (结构张力)
        S = -Σ w_e log w_e   (结构熵)
        
        Returns:
            (F, U, S)
        """
        # 结构张力 U = Σ_{p≥1} Σ_i W_i·Φ_i,  Φ_i = var(B_i) + h_δ(P_i - mean(B_i))
        # B_i = 细胞 i 的边界细胞势能；无有效边界的细胞不计入。
        # h_δ 是 |·| 的 Huber 平滑（δ_p = huber_scale/n_p）。原先直接用 |d|：
        # 势能按维归一化后量级 ~1/n，而 |d| 的梯度恒为 ±W，不随 d 的大小变化，
        # 微小的 d 也产生满幅推力，更新方向由 d 的符号决定。激活查询实体后，
        # 相连边的势能滞后，d<0，这一项把查询的直接邻居压得比远处实体还低
        # （basic_usage 图上邻居命中率 13%，低于随机的 18%）。
        # Huber 在 |d|≤δ 时为二次（梯度与差异成正比），在 |d|>δ 时与原 |d| 相同。
        U = 0.0
        for p in range(1, self.gg.max_dimension + 1):
            has, mean, _, var = self._boundary_stats(p, potentials)
            delta = self.huber_scale / max(len(potentials[p]), 1)
            Phi = var + self._huber(potentials[p] - mean, delta)
            U += float(np.sum(weights[p][has] * Phi[has]))
        
        # 结构熵 S
        S = 0.0
        for p in range(self.gg.max_dimension + 1):
            W_p = weights[p]
            W_p_norm = W_p / (np.sum(W_p) + 1e-10)  # 归一化
            W_p_norm = np.maximum(W_p_norm, 1e-10)  # 避免log(0)
            S += -np.sum(W_p_norm * np.log(W_p_norm))
        
        # 自由能
        F = U - self.T_cog * S

        return F, U, S

    def _refresh_free_energy(self) -> float:
        """
        按当前 potentials/weights 重算并写回 F/U/S。

        凡是直接修改 self.state.potentials / weights 的地方（activate_cells、
        拓扑相变）都必须调用，否则缓存的 free_energy 过期：有限差分梯度
        (F_plus - F_cached)/ε 会给每个分量加上同一个 (F_true - F_cached)/ε 的
        巨大偏移（实测 ~-7.7e4），下一步势能被抹平成均匀分布或全部截成 0。
        """
        # 图结构若在两次调用之间被修改，先重建索引
        self._ensure_structure()
        F, U, S = self._compute_free_energy(self.state.potentials, self.state.weights)
        self.state.free_energy = F
        self.state.structural_tension = U
        self.state.structural_entropy = S
        return F

    def compute_free_energy_gradient(
        self
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """
        计算自由能梯度（解析式，O(细胞数 + 边界对数)）

        原实现对每个分量做前向差分，每步 2n+1 次完整的 F 计算（总体 ~O(n³)）。
        解析梯度（d_i = P_i - mean(B_i)，k_i = |B_i|，q = W/Z，Z = ΣW + 1e-10）：

            ∂U/∂P_i         = W_i·h'(d_i)
            ∂U/∂P_b (b∈B_i) = W_i·( 2(P_b - mean_i)/k_i - h'(d_i)/k_i )
            ∂U/∂W_i         = Φ_i,     h' = clip(d/δ_p, -1, 1)
            ∂S/∂W_j         = (g_j - Σ_k g_k q_k)/Z,   g = -(log q + 1)  (q ≤ 1e-10 处为 0)
            ∇F              = ∇U - T_cog·∇S

        Huber 函数处处一阶可导，不再需要折点处的单侧导数约定。

        Returns:
            (∇_P F, ∇_W F)
        """
        P = self.state.potentials
        W = self.state.weights
        D = self.gg.max_dimension

        # 同步缓存的 F/U/S（evolve_step 用它作为 ΔF 的起点）
        self._refresh_free_energy()

        grad_P = {p: np.zeros(len(P[p])) for p in range(D + 1)}
        grad_W = {p: np.zeros(len(W[p])) for p in range(D + 1)}

        # ── ∇U ──
        for p in range(1, D + 1):
            owner, bidx, k = self._bnd[p]
            if len(owner) == 0:
                continue
            has, mean, dev, var = self._boundary_stats(p, P)
            k_safe = np.maximum(k, 1.0)
            d = P[p] - mean
            delta = self.huber_scale / max(len(P[p]), 1)
            hg = self._huber_grad(d, delta)
            w = np.where(has, W[p], 0.0)

            grad_P[p] += w * hg
            pair = w[owner] * (2.0 * dev - hg[owner]) / k_safe[owner]
            grad_P[p - 1] += np.bincount(bidx, weights=pair, minlength=len(P[p - 1]))
            grad_W[p] += np.where(has, var + self._huber(d, delta), 0.0)

        # ── -T·∇S ──
        for p in range(D + 1):
            W_p = W[p]
            if len(W_p) == 0:
                continue
            Z = np.sum(W_p) + 1e-10
            q = W_p / Z
            # q 被 max(q,1e-10) 截断的分量对 S 无一阶贡献
            g = np.where(q > 1e-10, -(np.log(np.maximum(q, 1e-10)) + 1.0), 0.0)
            dS_dW = (g - np.sum(g * q)) / Z
            grad_W[p] -= self.T_cog * dS_dW

        return grad_P, grad_W
    
    # ==================== 动力学演化 ====================
    
    def evolve_step(
        self,
        dt: float,
        external_drive: Optional[Dict[int, np.ndarray]] = None
    ) -> float:
        """
        时间步演化
        
        dP/dt = -1/τ_p * ∇_P F + 扩散 + 外部驱动
        dW/dt = -γ/τ_w * ∇_W F + η * Hebb(P) + 噪声
        
        Args:
            dt: 时间步长
            external_drive: 外部驱动 {dimension: drive_vector}
        
        Returns:
            ΔF (自由能变化)
        """
        logger.debug(f"演化步: dt={dt}")
        
        # 当前状态
        P = self.state.potentials
        W = self.state.weights

        # 计算梯度（内部会按当前 P/W 刷新 state.free_energy）
        grad_P, grad_W = self.compute_free_energy_gradient()
        # ΔF 的起点是本步开始时的真实 F，而不是上一步写入后又被外部修改过的缓存值
        F_old = self.state.free_energy
        
        # 更新势能
        P_new = {}
        for p in range(self.gg.max_dimension + 1):
            # 梯度下降。势能按维归一化（ΣP_p = 1，单个细胞 ~1/n_p），而 ∇_P U ~ W ~ 1，
            # 直接用欧氏梯度时每步改变量 dt/τ_p ≈ 0.1 远大于势能本身，显式 Euler 越过
            # 极小点来回跳（二周期振荡）。按势能的量级取度量 g = n_p·I，
            # 即在均值为 1 的坐标 x = n_p·P 中做梯度流: dP = -(1/τ_p)·∇_P F / n_p。
            # 实测振荡（末 20 步 ΔF 变号比例）100% → 0%，被截成 0 的顶点 17~52% → 0%。
            dP = -1.0 / self.tau_p * grad_P[p] / max(len(P[p]), 1)
            
            # 扩散项 (邻域势能传播)
            diffusion = self._compute_diffusion(p, P[p])
            dP += diffusion
            
            # 外部驱动
            if external_drive and p in external_drive:
                dP += external_drive[p]
            
            # 更新
            P_new[p] = P[p] + dt * dP
            
            # 非负约束 + 归一化
            P_new[p] = np.maximum(P_new[p], 0)
            P_sum = np.sum(P_new[p])
            if P_sum > 0:
                P_new[p] /= P_sum
        
        # 更新权重
        W_new = {}
        for p in range(self.gg.max_dimension + 1):
            # 梯度下降
            dW = -self.gamma / self.tau_w * grad_W[p]
            
            # Hebb学习 (频繁激活的连接增强)
            hebb_term = self.eta * self._compute_hebb_term(p, P_new[p])
            dW += hebb_term
            
            # 小噪声
            noise = 0.001 * np.random.randn(len(W[p]))
            dW += noise
            
            # 更新
            W_new[p] = W[p] + dt * dW
            
            # 正约束
            W_new[p] = np.maximum(W_new[p], 0.01)
        
        # 计算新自由能
        F_new, U_new, S_new = self._compute_free_energy(P_new, W_new)
        
        # 更新状态
        self.state = GraphBrainState(
            timestamp=self.state.timestamp + dt,
            potentials=P_new,
            weights=W_new,
            free_energy=F_new,
            structural_tension=U_new,
            structural_entropy=S_new
        )
        
        # 记录历史
        self.history.append(self.state.copy())
        
        # 计算变化
        delta_F = F_new - F_old
        
        logger.debug(
            f"演化完成: F={F_new:.4f}, ΔF={delta_F:.6f}, "
            f"U={U_new:.4f}, S={S_new:.4f}"
        )
        
        # 检测相变（相对近期涨落的突变）
        abs_dF = abs(delta_F)
        in_refractory = (
            self.state.timestamp - self._last_transition_time < self.cphl_refractory
        )
        scale = self._dF_scale
        is_jump = (
            scale is not None
            and abs_dF > self.cphl_ratio * scale
            and abs_dF > self.cphl_min_rel * max(abs(F_old), 1.0)
        )
        # 先用本步之前的尺度判定，再把本步计入滑动平均
        a = self.cphl_ema_alpha
        self._dF_scale = abs_dF if scale is None else (1 - a) * scale + a * abs_dF
        if is_jump and not in_refractory:
            logger.warning(
                f"检测到拓扑相变! |ΔF|={abs_dF:.4f} (近期尺度 {scale:.2e}, "
                f"{abs_dF / max(scale, 1e-300):.0f}x)"
            )
            self._trigger_phase_transition()
            self._last_transition_time = self.state.timestamp
            self.num_phase_transitions += 1
        
        return delta_F
    
    def _compute_diffusion(self, dimension: int, potentials: np.ndarray) -> np.ndarray:
        """
        计算扩散项 (势能在邻域传播)
        
        d_diffusion = Σ_neighbors (P_j - P_i) = (A·P - deg⊙P)
        A 为同维邻接矩阵（共享边界细胞，见 _ensure_structure）
        """
        A = self._adj[dimension]
        diffusion = A @ potentials - self._deg[dimension] * potentials
        return 0.1 * diffusion  # 缩放因子
    
    def _compute_hebb_term(self, dimension: int, potentials: np.ndarray) -> np.ndarray:
        """
        Hebb学习项: 同时激活的细胞连接增强
        
        ΔW_i ∝ P_i * mean(P_boundary(i))   （边界势能取当前 state，即更新前）
        无有效边界的细胞（含 0 维）为 0
        """
        if dimension == 0:
            return np.zeros(len(potentials))
        has, mean, _, _ = self._boundary_stats(dimension, self.state.potentials)
        return np.where(has, potentials * mean, 0.0)
    
    # ==================== 拓扑相变 (CPHL) ====================
    
    def _trigger_phase_transition(self):
        """触发认知范式热加载 (CPHL)"""
        logger.info("========== 拓扑相变开始 ==========")
        
        # 1. 识别高势能节点 (催化剂)
        catalysts = self._identify_catalysts()
        
        # 2. 结构重组 (雪崩式调整)
        self._restructure_topology(catalysts)
        
        # 3. 形成新吸引子
        self._form_attractors()

        # 4. 重组/锐化直接改了 state，必须同步 F/U/S
        self._refresh_free_energy()

        logger.info("========== 拓扑相变完成 ==========")
    
    def _identify_catalysts(self) -> Dict[int, List[int]]:
        """识别催化节点 (势能前10%)"""
        catalysts = {}
        
        for p in range(self.gg.max_dimension + 1):
            P_p = self.state.potentials[p]
            threshold = np.percentile(P_p, 90)
            catalysts[p] = np.where(P_p > threshold)[0].tolist()
        
        return catalysts
    
    def _restructure_topology(self, catalysts: Dict[int, List[int]]):
        """结构重组: 增强催化节点周围的连接"""
        for p, indices in catalysts.items():
            if len(indices) == 0:
                continue
            
            W_p = self.state.weights[p]
            # 增强催化节点权重
            W_p[indices] *= 1.5
            # 重新归一化
            W_p /= np.sum(W_p)
            self.state.weights[p] = W_p
    
    def _form_attractors(self):
        """形成吸引子 (高势能节点)"""
        for p in range(self.gg.max_dimension + 1):
            P_p = self.state.potentials[p]
            
            # Softmax 锐化 (强者更强)
            P_sharp = np.exp(5.0 * P_p)
            P_sharp /= np.sum(P_sharp)
            
            self.state.potentials[p] = P_sharp
    
    # ==================== 查询与激活 ====================
    
    @contextmanager
    def isolated(self):
        """
        隔离执行：退出时把引擎恢复到进入前的状态，用于无副作用的查询。
        
        查询 = 激活 + 演化若干步 + 读取结果。若直接在共享状态上做，
        上一次查询的激活、Hebb 权重变化、相变锐化都会带进下一次，
        导致结果依赖查询顺序、同一查询两次结果不同，且 history 每次 +N 步无限增长。
        
        恢复内容: state（势能/权重/F/U/S/时间）、history 长度、相变计数与不应期计时、
        全局 numpy RNG 状态（演化中的权重噪声取自 np.random；恢复后查询不消耗
        调用方的随机流，相同 RNG 状态下同一查询结果确定）。
        
        用法:
            with brain.isolated():
                brain.activate_cells(0, idx, 1.0)
                for _ in range(20): brain.evolve_step(0.1)
                top = brain.get_activated_cells(0, top_k=10)
        """
        saved_state = self.state.copy()
        saved_hist_len = len(self.history)
        saved_n_trans = self.num_phase_transitions
        saved_last_t = self._last_transition_time
        saved_dF_scale = self._dF_scale
        saved_rng = np.random.get_state()
        try:
            yield self
        finally:
            self.state = saved_state
            del self.history[saved_hist_len:]
            self.num_phase_transitions = saved_n_trans
            self._last_transition_time = saved_last_t
            self._dF_scale = saved_dF_scale
            np.random.set_state(saved_rng)
    
    def activate_cells(
        self,
        dimension: int,
        cell_indices: List[int],
        strength: float = 1.0
    ):
        """
        激活指定细胞 (模拟查询/输入)
        
        Args:
            dimension: 维度
            cell_indices: 细胞索引列表
            strength: 激活强度
        """
        P_p = self.state.potentials[dimension]
        
        # 激活指定细胞
        for idx in cell_indices:
            if 0 <= idx < len(P_p):
                P_p[idx] += strength
        
        # 归一化
        P_p /= np.sum(P_p)
        self.state.potentials[dimension] = P_p

        # 激活改变了势能，同步 F/U/S（否则下一步梯度基准过期）
        self._refresh_free_energy()

        logger.info(f"激活 {len(cell_indices)} 个细胞 (dim={dimension}, strength={strength})")
    
    def get_activated_cells(
        self,
        dimension: int,
        top_k: int = 10
    ) -> List[Tuple[str, float]]:
        """
        获取当前最激活的细胞
        
        Returns:
            [(cell_id, potential), ...]
        """
        P_p = self.state.potentials[dimension]
        cell_ids = self._cell_ids(dimension)
        
        # 排序
        indices = np.argsort(P_p)[::-1][:top_k]
        
        return [
            (cell_ids[i], float(P_p[i]))
            for i in indices
        ]
    
    # ==================== 统计与可视化 ====================
    
    def get_evolution_summary(self) -> Dict:
        """获取演化摘要"""
        if len(self.history) < 2:
            return {}
        
        F_history = [s.free_energy for s in self.history]
        U_history = [s.structural_tension for s in self.history]
        S_history = [s.structural_entropy for s in self.history]
        
        return {
            'num_steps': len(self.history),
            'final_F': F_history[-1],
            'delta_F_total': F_history[-1] - F_history[0],
            'F_min': min(F_history),
            'F_max': max(F_history),
            'avg_U': np.mean(U_history),
            'avg_S': np.mean(S_history),
            # 实际触发次数（含不应期过滤），而不是事后按 ΔF 重算
            'phase_transitions': self.num_phase_transitions,
        }
    
    def print_state_report(self):
        """打印当前状态报告"""
        print("=" * 60)
        print("图脑状态报告")
        print("=" * 60)
        
        print(f"\n时间: t={self.state.timestamp:.2f}")
        print(f"自由能 F = {self.state.free_energy:.4f}")
        print(f"  结构张力 U = {self.state.structural_tension:.4f}")
        print(f"  结构熵 S = {self.state.structural_entropy:.4f}")
        print(f"  认知温度 T = {self.T_cog:.2f}")
        
        print("\n各维度激活最高的细胞:")
        for p in range(self.gg.max_dimension + 1):
            top_cells = self.get_activated_cells(p, top_k=3)
            print(f"  {p}-细胞:")
            for cid, pot in top_cells:
                print(f"    {cid}: P={pot:.4f}")
        
        summary = self.get_evolution_summary()
        if summary:
            print(f"\n演化摘要:")
            print(f"  总步数: {summary['num_steps']}")
            print(f"  相变次数: {summary['phase_transitions']}")
            print(f"  ΔF总计: {summary['delta_F_total']:.4f}")
        
        print("=" * 60)


if __name__ == "__main__":
    # 测试代码
    logging.basicConfig(level=logging.INFO)
    
    # 以模块方式运行: python -m apt.memory.graph_rag.<本模块>
    from apt.memory.graph_rag.generalized_graph import GeneralizedGraph
    
    print("=== 测试: 图脑演化 ===\n")
    
    # 构建知识图谱
    triples = [
        ("AI", "需要", "数据"),
        ("AI", "需要", "算力"),
        ("数据", "来自", "互联网"),
        ("算力", "来自", "GPU")
    ]
    
    kg = GeneralizedGraph.from_knowledge_triples(triples)
    brain = GraphBrainEngine(kg, T_cog=1.0)
    
    # 初始状态
    brain.print_state_report()
    
    # 演化100步
    print("\n开始演化...")
    for step in range(100):
        delta_F = brain.evolve_step(dt=0.1)
        
        if step % 20 == 0:
            print(f"Step {step}: F={brain.state.free_energy:.4f}, ΔF={delta_F:.6f}")
    
    # 最终状态
    print("\n")
    brain.print_state_report()
