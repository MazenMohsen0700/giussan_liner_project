import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
from copy import deepcopy

EPS = 1e-12 

class GaussianAlgorithms:
    def __init__(self):
        pass

    def format_number(self, v):
        try:
            if abs(v - int(round(v))) < EPS:
                return str(int(round(v)))
        except:
            pass
        s = f"{v:.8f}".rstrip("0").rstrip(".")
        if s == "-0":
            return "0"
        return s

    def format_matrix(self, A):
        lines = []
        for row in A:
            left = "  ".join(f"{self.format_number(v):>10}" for v in row[:-1])
            right = self.format_number(row[-1])
            lines.append(f"[ {left}  |  {right} ]")
        return "\n".join(lines)

    def choose_pivot_row(self, A, col, start_row):
        n = len(A)
        if abs(A[start_row][col] - 1.0) < EPS:
            return start_row, f"Row {start_row+1} already has pivot = 1."
        for r in range(start_row + 1, n):
            if abs(A[r][col] - 1.0) < EPS:
                return r, f"Found pivot = 1 at row {r+1}, swapping with row {start_row+1}."
        for r in range(start_row, n):
            if abs(A[r][col]) > EPS:
                return r, f"Using first nonzero pivot at row {r+1} (value = {self.format_number(A[r][col])})."
        return None, "No valid pivot found in this column."

    def gaussian_steps(self, A):
        A = deepcopy(A)
        n, m = len(A), len(A[0])
        steps = ["Initial augmented matrix:", self.format_matrix(A)]
        row = 0
        pivots = []

        for col in range(m - 1):
            sel, reason = self.choose_pivot_row(A, col, row)
            if sel is None:
                continue
            steps.append(reason)

            if sel != row:
                A[row], A[sel] = A[sel], A[row]
                steps.append(f"Swap R{row+1} <-> R{sel+1}")
                steps.append(self.format_matrix(A))

            pivot = A[row][col]
            if abs(pivot - 1.0) > EPS:
                for j in range(col, m):
                    A[row][j] /= pivot
                steps.append(f"Divide R{row+1} by {self.format_number(pivot)} to make pivot = 1")
                steps.append(self.format_matrix(A))

            for r in range(row + 1, n):
                factor = A[r][col]
                if abs(factor) > EPS:
                    for j in range(col, m):
                        A[r][j] -= factor * A[row][j]
                    steps.append(f"R{r+1} = R{r+1} - ({self.format_number(factor)}) * R{row+1}")
                    steps.append(self.format_matrix(A))

            pivots.append((row, col))
            row += 1
            if row == n:
                break

        num_vars = m - 1
        inconsistent = False
        for i in range(n):
            if all(abs(A[i][j]) < EPS for j in range(num_vars)) and abs(A[i][-1]) > EPS:
                inconsistent = True
                break

        pivot_cols = [c for r, c in pivots]
        free_vars = [i for i in range(num_vars) if i not in pivot_cols]

        if inconsistent:
            solution_type = "No Solution"
        elif len(pivot_cols) < num_vars:
            solution_type = "Infinite Solutions"
        else:
            solution_type = "Unique Solution"

        steps.append("After forward elimination (upper triangular):")
        steps.append(self.format_matrix(A))
        if solution_type != "Unique Solution":
            steps.append(f"Solution Type: {solution_type}")

        x_values = [None] * num_vars
        expressions = [None] * num_vars

        for r, c in reversed(pivots):
            rhs = A[r][-1]
            expr_terms = []
            sum_known = 0.0
            for j in range(c + 1, num_vars):
                coeff = A[r][j]
                if abs(coeff) < EPS:
                    continue
                if x_values[j] is None:
                    expr_terms.append((coeff, j))
                else:
                    sum_known += coeff * x_values[j]
            val = rhs - sum_known
            x_values[c] = val
            expr_str = f"{self.format_number(val)}"
            for coeff, j in expr_terms:
                sign_coeff = -coeff
                expr_str += f" + ({self.format_number(sign_coeff)})*x{j+1}"
            expressions[c] = expr_str
            steps.append(f"x{c+1} = {expr_str} (from R{r+1})")

        for fv in free_vars:
            expressions[fv] = "Free variable (parameter)"

        solutions = []
        for i in range(num_vars):
            if solution_type == "No Solution":
                solutions.append((f"x{i+1}", "No solution"))
            elif solution_type == "Unique Solution":
                solutions.append((f"x{i+1}", x_values[i]))
            else:
                solutions.append((f"x{i+1}", expressions[i]))

        solutions.append(("System Type", solution_type))
        return steps, solutions

    def gauss_jordan_steps(self, A):
        A = deepcopy(A)
        n, m = len(A), len(A[0])
        steps = ["Initial augmented matrix:", self.format_matrix(A)]
        row = 0
        pivots = []

        for col in range(m - 1):
            sel, reason = self.choose_pivot_row(A, col, row)
            if sel is None:
                continue
            steps.append(reason)

            if sel != row:
                A[row], A[sel] = A[sel], A[row]
                steps.append(f"Swap R{row+1} <-> R{sel+1}")
                steps.append(self.format_matrix(A))

            pivot = A[row][col]
            if abs(pivot - 1.0) > EPS:
                for j in range(col, m):
                    A[row][j] /= pivot
                steps.append(f"Divide R{row+1} by {self.format_number(pivot)} to make pivot = 1")
                steps.append(self.format_matrix(A))

            for r in range(n):
                if r == row:
                    continue
                factor = A[r][col]
                if abs(factor) > EPS:
                    for j in range(col, m):
                        A[r][j] -= factor * A[row][j]
                    steps.append(f"R{r+1} = R{r+1} - ({self.format_number(factor)}) * R{row+1}")
                    steps.append(self.format_matrix(A))

            pivots.append((row, col))
            row += 1
            if row == n:
                break

        num_vars = m - 1
        inconsistent = False
        for i in range(n):
            if all(abs(A[i][j]) < EPS for j in range(num_vars)) and abs(A[i][-1]) > EPS:
                inconsistent = True
                break

        pivot_cols = [c for r, c in pivots]
        free_vars = [i for i in range(num_vars) if i not in pivot_cols]

        if inconsistent:
            solution_type = "No Solution"
        elif len(pivot_cols) < num_vars:
            solution_type = "Infinite Solutions"
        else:
            solution_type = "Unique Solution"

        steps.append("Final RREF:")
        steps.append(self.format_matrix(A))
        if solution_type != "Unique Solution":
            steps.append(f"Solution Type: {solution_type}")

        expressions = [None] * num_vars
        numeric_vals = [None] * num_vars
        for r, c in pivots:
            rhs = A[r][-1]
            expr_str = f"{self.format_number(rhs)}"
            for j in range(c + 1, num_vars):
                coeff = A[r][j]
                if abs(coeff) > EPS:
                    sign_coeff = -coeff
                    expr_str += f" + ({self.format_number(sign_coeff)})*x{j+1}"
            expressions[c] = expr_str
            numeric_vals[c] = rhs
            steps.append(f"x{c+1} = {expr_str} (pivot at R{r+1},C{c+1})")

        for fv in free_vars:
            expressions[fv] = "Free variable (parameter)"

        solutions = []
        for i in range(num_vars):
            if solution_type == "No Solution":
                solutions.append((f"x{i+1}", "No solution"))
            elif solution_type == "Unique Solution":
                solutions.append((f"x{i+1}", numeric_vals[i]))
            else:
                solutions.append((f"x{i+1}", expressions[i]))
        solutions.append(("System Type", solution_type))
        return steps, solutions




class GaussianEliminationGUI:
    def __init__(self):
        self.window = tk.Tk()
        self.window.title("Gauss / Gauss-Jordan Solver")
        self.window.geometry("950x720")
        self.alg = GaussianAlgorithms()
        self.matrix_entries = []
        self.create_widgets()

    def create_widgets(self):
        main = ttk.Frame(self.window)
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        ttk.Label(main, text="Gauss Elimination & Gauss-Jordan Solver", font=("Arial", 16, "bold")).pack(pady=8)

        dims = ttk.LabelFrame(main, text="Matrix Dimensions (Aurgmented allowed)")
        dims.pack(fill=tk.X, pady=6)
        ttk.Label(dims, text="Rows (n):").grid(row=0, column=0, padx=6, pady=6)
        self.rows_entry = ttk.Entry(dims, width=8); self.rows_entry.grid(row=0, column=1, padx=6, pady=6)
        ttk.Label(dims, text="Columns (m):").grid(row=0, column=2, padx=6, pady=6)
        self.cols_entry = ttk.Entry(dims, width=8); self.cols_entry.grid(row=0, column=3, padx=6, pady=6)
        ttk.Button(dims, text="Create Matrix", command=self.create_matrix).grid(row=0, column=4, padx=8)
        ttk.Label(dims, text="Method:").grid(row=0, column=5, padx=6)
        self.method_combo = ttk.Combobox(dims, values=["Gauss Elimination", "Gauss Jordan"], state="readonly", width=18)
        self.method_combo.current(0); self.method_combo.grid(row=0, column=6, padx=6)

        self.matrix_frame = ttk.LabelFrame(main, text="Enter Matrix Values (last column is RHS)")
        self.matrix_frame.pack(fill=tk.BOTH, expand=True, pady=8)

        btns = ttk.Frame(main); btns.pack(fill=tk.X, pady=6)
        ttk.Button(btns, text="Solve", command=self.solve_system).pack(side=tk.LEFT, padx=6)
        ttk.Button(btns, text="Clear All", command=self.clear_all).pack(side=tk.LEFT, padx=6)

        results = ttk.LabelFrame(main, text="Solutions"); results.pack(fill=tk.X, pady=6)
        self.solutions_text = tk.Text(results, height=8); self.solutions_text.pack(fill=tk.X, padx=5, pady=5)

        steps = ttk.LabelFrame(main, text="Solution Steps"); steps.pack(fill=tk.BOTH, expand=True, pady=6)
        self.steps_text = scrolledtext.ScrolledText(steps, height=20); self.steps_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

       
        self.steps_text.tag_config("error", foreground="red")
        self.steps_text.tag_config("highlight", foreground="blue")
        self.steps_text.tag_config("success", foreground="green")

        self.solutions_text.tag_config("error", foreground="red")
        self.solutions_text.tag_config("highlight", foreground="blue")
        self.solutions_text.tag_config("success", foreground="green")

    def create_matrix(self):
        try:
            n = int(self.rows_entry.get()); m = int(self.cols_entry.get())
            if n <= 0 or m <= 1:
                raise ValueError
        except:
            messagebox.showerror("Error", "Please enter valid positive integers (n>0 and m>1).")
            return

        for w in self.matrix_frame.winfo_children(): w.destroy()
        self.matrix_entries = []
        for i in range(n):
            row_widgets = []
            for j in range(m):
                if j == m - 1:
                    ttk.Label(self.matrix_frame, text="|").grid(row=i, column=j*2, padx=2)
                e = ttk.Entry(self.matrix_frame, width=10)
                e.grid(row=i, column=j*2 + 1, padx=2, pady=2)
                row_widgets.append(e)
            self.matrix_entries.append(row_widgets)

    def get_matrix_values(self):
        if not self.matrix_entries:
            raise ValueError("Matrix not created")
        mat = []
        for i, row in enumerate(self.matrix_entries):
            vals = []
            for j, e in enumerate(row):
                txt = e.get().strip()
                if txt == "":
                    raise ValueError(f"Empty entry at ({i+1},{j+1})")
                vals.append(float(txt))
            mat.append(vals)
        return mat

    def solve_system(self):
        try:
            A = deepcopy(self.get_matrix_values())
            method = self.method_combo.get()
            self.steps_text.delete(1.0, tk.END)
            self.solutions_text.delete(1.0, tk.END)

            if method == "Gauss Elimination":
                steps, solutions = self.alg.gaussian_steps(A)
            else:
                steps, solutions = self.alg.gauss_jordan_steps(A)

            for st in steps:
                if "No Solution" in st:
                    self.steps_text.insert(tk.END, st + "\n\n", "error")
                elif "Infinite" in st:
                    self.steps_text.insert(tk.END, st + "\n\n", "highlight")
                elif "pivot" in st or "Unique Solution" in st:
                    self.steps_text.insert(tk.END, st + "\n\n", "success")
                else:
                    self.steps_text.insert(tk.END, st + "\n\n")

            sys_type = None
            for var, val in solutions:
                if var == "System Type":
                    sys_type = val
                    continue
                if isinstance(val, (int, float)):
                    line = f"{var} = {self.alg.format_number(val)}\n"
                else:
                    line = f"{var} = {val}\n"

                if "No" in line:
                    self.solutions_text.insert(tk.END, line, "error")
                elif "Infinite" in line:
                    self.solutions_text.insert(tk.END, line, "highlight")
                else:
                    self.solutions_text.insert(tk.END, line)

            if sys_type is not None and sys_type != "Unique Solution":
                if "No" in sys_type:
                    self.solutions_text.insert(tk.END, f"\nSystem Type: {sys_type}\n", "error")
                elif "Infinite" in sys_type:
                    self.solutions_text.insert(tk.END, f"\nSystem Type: {sys_type}\n", "highlight")

        except Exception as e:
            messagebox.showerror("Error", str(e))

    def clear_all(self):
        for row in self.matrix_entries:
            for e in row:
                e.delete(0, tk.END)
        self.steps_text.delete(1.0, tk.END)
        self.solutions_text.delete(1.0, tk.END)
        self.rows_entry.delete(0, tk.END)
        self.cols_entry.delete(0, tk.END)
        for w in self.matrix_frame.winfo_children():
            w.destroy()
        self.matrix_entries = []

    def run(self):
        self.window.mainloop()


if __name__ == "__main__":
    GaussianEliminationGUI().run()
