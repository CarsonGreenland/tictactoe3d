"""
3D Tic-Tac-Toe in Pygame
Board: Nx x Ny x Nz, win R in a row. Human (X) vs Computer (O).
AI: iterative-deepening minimax + alpha-beta, time-limited, configurable branching.
"""

import pygame
import sys
import math
import random
import time

BG        = (30,  30,  40)
GRID_COL  = (80,  80, 110)
EMPTY_COL = (50,  50,  70)
X_COL     = (100, 200, 255)
O_COL     = (255, 120,  80)
WIN_COL   = (255, 230,  50)
TEXT_COL  = (220, 220, 240)
BTN_COL   = (60,  60,  90)
BTN_HOV   = (90,  90, 130)
LAYER_COL = (160, 160, 200)
PANEL_COL = (40,  40,  60)
DIM_COL   = (100, 100, 130)

WIN_W, WIN_H = 940, 720
MAX_BRANCH_CAP = 216   # 6^3, absolute upper bound


# ── Game logic ────────────────────────────────────────────────────────────────

def all_lines(nx, ny, nz, r):
    lines = []
    seen = set()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) == (0, 0, 0):
                    continue
                d = (dx, dy, dz)
                if (-dx, -dy, -dz) in seen:
                    continue
                seen.add(d)
                for x in range(nx):
                    for y in range(ny):
                        for z in range(nz):
                            line, cx, cy, cz = [], x, y, z
                            for _ in range(r):
                                if 0 <= cx < nx and 0 <= cy < ny and 0 <= cz < nz:
                                    line.append((cx, cy, cz))
                                    cx += dx; cy += dy; cz += dz
                                else:
                                    break
                            if len(line) == r:
                                lines.append(tuple(line))
    return lines


class Board:
    def __init__(self, nx, ny, nz, r):
        self.nx, self.ny, self.nz, self.r = nx, ny, nz, r
        self.cells = {(x, y, z): None
                      for x in range(nx) for y in range(ny) for z in range(nz)}
        self.lines = all_lines(nx, ny, nz, r)
        self.winner = None
        self.winning_line = []

    def total_cells(self):
        return self.nx * self.ny * self.nz

    def empty_cells(self):
        # sorted for determinism
        return sorted(k for k, v in self.cells.items() if v is None)

    def place(self, pos, player):
        if self.cells.get(pos) is not None:
            return False
        self.cells[pos] = player
        for line in self.lines:
            if pos in line and all(self.cells[p] == player for p in line):
                self.winner = player
                self.winning_line = list(line)
                break
        return True

    def is_draw(self):
        return self.winner is None and not self.empty_cells()

    def clone(self):
        b = Board.__new__(Board)
        b.nx, b.ny, b.nz, b.r = self.nx, self.ny, self.nz, self.r
        b.cells = dict(self.cells)
        b.lines = self.lines
        b.winner = self.winner
        b.winning_line = list(self.winning_line)
        return b


# ── AI ────────────────────────────────────────────────────────────────────────

class Timeout(Exception):
    pass

_nodes = 0

def heuristic(board, ai, human):
    score = 0
    for line in board.lines:
        vals = [board.cells[p] for p in line]
        pc, oc = vals.count(ai), vals.count(human)
        if oc == 0 and pc > 0:
            score += 10 ** pc
        elif pc == 0 and oc > 0:
            score -= 10 ** oc
    return score


def minimax(board, depth, alpha, beta, maximising, ai, human, deadline, max_branch):
    global _nodes
    _nodes += 1
    if time.time() > deadline:
        raise Timeout()

    if board.winner == ai:
        return 10000 + depth, None
    if board.winner == human:
        return -10000 - depth, None
    if board.is_draw() or depth == 0:
        return heuristic(board, ai, human), None

    empties = board.empty_cells()
    if len(empties) > max_branch:
        # deterministic subset: take first max_branch by sorted order
        empties = empties[:max_branch]

    best_move = None
    if maximising:
        best = -math.inf
        for pos in empties:
            b2 = board.clone()
            b2.place(pos, ai)
            val, _ = minimax(b2, depth-1, alpha, beta, False, ai, human, deadline, max_branch)
            if val > best:
                best, best_move = val, pos
            alpha = max(alpha, best)
            if beta <= alpha:
                break
        return best, best_move
    else:
        best = math.inf
        for pos in empties:
            b2 = board.clone()
            b2.place(pos, human)
            val, _ = minimax(b2, depth-1, alpha, beta, True, ai, human, deadline, max_branch)
            if val < best:
                best, best_move = val, pos
            beta = min(beta, best)
            if beta <= alpha:
                break
        return best, best_move


def ai_move(board, max_depth, max_seconds, max_branch):
    """Iterative deepening with time limit. Returns (pos, depth_reached, nodes)."""
    global _nodes
    _nodes = 0
    deadline = time.time() + max_seconds
    empties = board.empty_cells()
    if not empties:
        return None, 0, 0

    best_pos = empties[0]   # deterministic default
    best_depth = 0

    for depth in range(1, max_depth + 1):
        try:
            _, pos = minimax(board, depth, -math.inf, math.inf,
                             True, 'O', 'X', deadline, max_branch)
            if pos is not None:
                best_pos = pos
            best_depth = depth
        except Timeout:
            break

    return best_pos, best_depth, _nodes


# ── UI helpers ────────────────────────────────────────────────────────────────

class Button:
    def __init__(self, rect, label, callback):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.callback = callback
        self.hovered = False

    def draw(self, surf, font):
        col = BTN_HOV if self.hovered else BTN_COL
        pygame.draw.rect(surf, col, self.rect, border_radius=6)
        pygame.draw.rect(surf, GRID_COL, self.rect, 1, border_radius=6)
        txt = font.render(self.label, True, TEXT_COL)
        surf.blit(txt, txt.get_rect(center=self.rect.center))

    def handle(self, event):
        if event.type == pygame.MOUSEMOTION:
            self.hovered = self.rect.collidepoint(event.pos)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.callback(); return True
        return False


class Spinner:
    """Label [−] value [+] — value display width adjusts for larger numbers."""
    def __init__(self, x, y, label, get_fn, set_fn, lo, hi, font, wide=False):
        self.label = label
        self.get, self.set = get_fn, set_fn
        self.lo, self.hi = lo, hi
        self.font = font
        self.x, self.y = x, y
        vx = x + (88 if wide else 82)
        self.minus_rect = pygame.Rect(vx,      y, 26, 26)
        self.val_x      = vx + 30
        self.plus_rect  = pygame.Rect(vx + (54 if wide else 46), y, 26, 26)

    def draw(self, surf):
        surf.blit(self.font.render(self.label + ":", True, TEXT_COL), (self.x, self.y + 5))
        for rect, sym in [(self.minus_rect, "−"), (self.plus_rect, "+")]:
            pygame.draw.rect(surf, BTN_COL, rect, border_radius=4)
            t = self.font.render(sym, True, TEXT_COL)
            surf.blit(t, t.get_rect(center=rect.center))
        val = self.font.render(str(self.get()), True, X_COL)
        surf.blit(val, (self.val_x, self.y + 5))

    def handle(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.minus_rect.collidepoint(event.pos):
                self.set(max(self.lo, self.get() - 1)); return True
            if self.plus_rect.collidepoint(event.pos):
                self.set(min(self.hi, self.get() + 1)); return True
        return False


# ── Main Game ─────────────────────────────────────────────────────────────────

class Game:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        pygame.display.set_caption("3D Tic-Tac-Toe")
        self.clock = pygame.time.Clock()
        self.font_sm = pygame.font.SysFont("monospace", 15)
        self.font_md = pygame.font.SysFont("monospace", 18, bold=True)

        self._nx = self._ny = self._nz = self._r = 3
        self._ai_depth  = 4
        self._ai_time   = 5
        self._ai_branch = 27   # default = full 3x3x3
        self.view_axes = [0, 1, 2]
        self.board = None
        self.human_turn = True
        self.game_over = False
        self.status = ""
        self.ai_pending = False
        self.ai_timer = 0
        self.last_nodes = 0
        self.last_depth = 0

        self._build_ui()
        self.new_game()

    # settings
    def _gx(self): return self._nx
    def _sx(self, v): self._nx = v; self._clamp()
    def _gy(self): return self._ny
    def _sy(self, v): self._ny = v; self._clamp()
    def _gz(self): return self._nz
    def _sz(self, v): self._nz = v; self._clamp()
    def _gr(self): return self._r
    def _sr(self, v): self._r = max(2, min(v, max(self._nx, self._ny, self._nz)))
    def _clamp(self):
        self._r = max(2, min(self._r, max(self._nx, self._ny, self._nz)))
        self._ai_branch = min(self._ai_branch, self._nx * self._ny * self._nz)
    def _gd(self): return self._ai_depth
    def _sd(self, v): self._ai_depth = v
    def _gt(self): return self._ai_time
    def _st(self, v): self._ai_time = v
    def _gb(self): return self._ai_branch
    def _sb(self, v): self._ai_branch = max(1, min(v, self._nx * self._ny * self._nz))

    def _build_ui(self):
        x0, y0, gap = 14, 14, 33
        f = self.font_sm
        self.spinners = [
            Spinner(x0, y0,           "Nx",     self._gx, self._sx, 2, 6,  f),
            Spinner(x0, y0+gap,       "Ny",     self._gy, self._sy, 2, 6,  f),
            Spinner(x0, y0+gap*2,     "Nz",     self._gz, self._sz, 2, 6,  f),
            Spinner(x0, y0+gap*3,     "R",      self._gr, self._sr, 2, 6,  f),
            Spinner(x0, y0+gap*4+6,   "Depth",  self._gd, self._sd, 1, 6,  f),
            Spinner(x0, y0+gap*5+6,   "Time(s)",self._gt, self._st, 1, 30, f),
            Spinner(x0, y0+gap*6+6,   "Branch", self._gb, self._sb, 1, MAX_BRANCH_CAP, f, wide=True),
        ]
        self.new_btn = Button((x0, y0+gap*7+14, 168, 32), "New Game", self.new_game)
        self.rot_l   = Button((WIN_W-196, WIN_H-48, 90, 30), "← Rotate", self.rotate_left)
        self.rot_r   = Button((WIN_W-100, WIN_H-48, 90, 30), "Rotate →", self.rotate_right)

    def new_game(self):
        self.board = Board(self._nx, self._ny, self._nz, self._r)
        # clamp branch to actual cell count
        self._ai_branch = min(self._ai_branch, self.board.total_cells())
        self.view_axes = [0, 1, 2]
        self.human_turn = True
        self.game_over = False
        self.ai_pending = False
        self.last_nodes = self.last_depth = 0
        self.status = f"Your turn (X) — {self._r} in a row to win"

    def rotate_left(self):
        self.view_axes = [self.view_axes[2], self.view_axes[0], self.view_axes[1]]

    def rotate_right(self):
        self.view_axes = [self.view_axes[1], self.view_axes[2], self.view_axes[0]]

    def _view_dims(self):
        d = [self.board.nx, self.board.ny, self.board.nz]
        return d[self.view_axes[0]], d[self.view_axes[1]], d[self.view_axes[2]]

    def _to_board(self, vx, vy, vz):
        r = [0, 0, 0]
        r[self.view_axes[0]] = vx
        r[self.view_axes[1]] = vy
        r[self.view_axes[2]] = vz
        return tuple(r)

    def _cell_rects(self):
        bx, by = 192, 8
        bw, bh = WIN_W - 200, WIN_H - 70
        vdx, vdy, vdz = self._view_dims()
        layer_gap = 14
        lw = (bw - layer_gap * (vdz - 1)) // vdz
        mg = 6
        cs = min(max(18, (lw - mg*(vdx+1)) // vdx),
                 max(18, (bh - mg*(vdy+1) - 28) // vdy),
                 72)
        rects = {}
        for vz in range(vdz):
            lx = bx + vz * (lw + layer_gap)
            for vx in range(vdx):
                for vy in range(vdy):
                    rx = lx + mg + vx*(cs+mg)
                    ry = by + 28 + mg + vy*(cs+mg)
                    rects[(vx, vy, vz)] = (pygame.Rect(rx, ry, cs, cs),
                                           lx + lw//2, by + 8)
        return rects, cs

    def draw_board(self):
        rects, cs = self._cell_rects()
        win_set = set(map(tuple, self.board.winning_line))
        drawn = set()
        for (vx, vy, vz), (r, lcx, lcy) in rects.items():
            if vz not in drawn:
                drawn.add(vz)
                ax = ['X','Y','Z'][self.view_axes[2]]
                lbl = self.font_sm.render(f"Layer {vz+1}  ({ax}={vz+1})", True, LAYER_COL)
                self.screen.blit(lbl, lbl.get_rect(centerx=lcx, y=lcy))
            bp = self._to_board(vx, vy, vz)
            val = self.board.cells.get(bp)
            in_win = tuple(bp) in win_set
            bg = WIN_COL if in_win else EMPTY_COL
            pygame.draw.rect(self.screen, bg, r, border_radius=5)
            pygame.draw.rect(self.screen, GRID_COL, r, 1, border_radius=5)
            if val == 'X':
                col = (20,20,30) if in_win else X_COL
                m = cs//2 - 6
                cx, cy = r.centerx, r.centery
                pygame.draw.line(self.screen, col, (cx-m,cy-m),(cx+m,cy+m), 3)
                pygame.draw.line(self.screen, col, (cx+m,cy-m),(cx-m,cy+m), 3)
            elif val == 'O':
                col = (20,20,30) if in_win else O_COL
                pygame.draw.circle(self.screen, col, r.center, cs//2-6, 3)
        return rects

    def handle_click(self, pos, rects):
        if self.game_over or not self.human_turn or self.ai_pending:
            return
        for (vx, vy, vz), (r, _, _) in rects.items():
            if r.collidepoint(pos):
                bp = self._to_board(vx, vy, vz)
                if self.board.cells.get(bp) is None:
                    self.board.place(bp, 'X')
                    self._after_move('X')
                return

    def _after_move(self, player):
        if self.board.winner:
            self.status = "🎉 You win!" if player == 'X' else "Computer wins!"
            self.game_over = True
        elif self.board.is_draw():
            self.status = "It's a draw!"; self.game_over = True
        elif player == 'X':
            self.human_turn = False
            self.ai_pending = True
            self.ai_timer = 0
            self.status = "Computer thinking…"
        else:
            self.human_turn = True
            self.ai_pending = False
            self.status = f"Your turn (X) — {self._r} in a row to win"

    def run(self):
        rects = {}
        while True:
            dt = self.clock.tick(30)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit(); sys.exit()
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_LEFT:  self.rotate_left()
                    if event.key == pygame.K_RIGHT: self.rotate_right()
                    if event.key == pygame.K_n:     self.new_game()
                for sp in self.spinners:
                    sp.handle(event)
                self.new_btn.handle(event)
                self.rot_l.handle(event)
                self.rot_r.handle(event)
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.handle_click(event.pos, rects)

            if self.ai_pending and not self.game_over:
                self.ai_timer += dt
                if self.ai_timer >= 300:
                    pos, depth, nodes = ai_move(
                        self.board, self._ai_depth, self._ai_time, self._ai_branch)
                    self.last_depth = depth
                    self.last_nodes = nodes
                    if pos:
                        self.board.place(pos, 'O')
                        self._after_move('O')
                    self.ai_pending = False

            # ── Draw ──────────────────────────────────────────────────────
            self.screen.fill(BG)
            pygame.draw.rect(self.screen, PANEL_COL, (0, 0, 190, WIN_H))

            for sp in self.spinners:
                sp.draw(self.screen)
            self.new_btn.draw(self.screen, self.font_sm)

            info_y = 310
            for line, col in [("←/→: rotate", LAYER_COL),
                               ("N: new game",  LAYER_COL),
                               ("",             LAYER_COL),
                               ("X = You",      X_COL),
                               ("O = CPU",      O_COL)]:
                self.screen.blit(self.font_sm.render(line, True, col), (14, info_y))
                info_y += 20

            # max branch label
            max_cells = self._nx * self._ny * self._nz
            t = self.font_sm.render(f"(max {max_cells})", True, DIM_COL)
            # find branch spinner y
            branch_sp = self.spinners[6]
            self.screen.blit(t, (branch_sp.plus_rect.right + 4, branch_sp.y + 5))

            if self.last_nodes:
                info_y += 4
                for line in [f"depth: {self.last_depth}",
                              f"nodes: {self.last_nodes:,}"]:
                    self.screen.blit(self.font_sm.render(line, True, DIM_COL), (14, info_y))
                    info_y += 18

            rects = self.draw_board()

            pygame.draw.rect(self.screen, PANEL_COL, (0, WIN_H-52, WIN_W, 52))
            st_col = WIN_COL if self.game_over else TEXT_COL
            st = self.font_md.render(self.status, True, st_col)
            self.screen.blit(st, st.get_rect(centerx=WIN_W//2, centery=WIN_H-34))

            self.rot_l.draw(self.screen, self.font_sm)
            self.rot_r.draw(self.screen, self.font_sm)

            pygame.display.flip()


if __name__ == "__main__":
    Game().run()
