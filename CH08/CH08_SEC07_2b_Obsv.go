//go:generate bash -c "rm -f CH08_SEC07_2b_Obsv*.png"
//go:generate gd -o CH08_SEC07_2b_Obsv.md CH08_SEC07_2b_Obsv.go

package main

import (
	"fmt"
	"log"

	"gonum.org/v1/gonum/mat"
)

func main() {
	const (
		m = 1.0   // pendulum mass
		M = 5.0   // cart mass
		L = 2.0   // pendulum length
		g = -10.0 // gravity
		d = 1.0   // cart damping

		b = -1.0 // pendulum down (b=-1)
	)

	A := mat.NewDense(4, 4, []float64{
		0, 1, 0, 0,
		0, -d / M, b * m * g / M, 0,
		0, 0, 0, 1,
		0, -b * d / (M * L), -b * (m + M) * g / (M * L), 0,
	})

	/*{md}
	The observability matrix has a determinant of zero if x is not measured, because
	nothing else depends on x.
	*/

	C := mat.NewDense(1, 4, []float64{0, 0, 1, 0}) // only observable if x measured... because x can't be
	O := obsv(A, C)
	fmt.Printf("Observability matrix:\n%.4g\n", mat.Formatted(O))
	fmt.Printf("Observability matrix determinant: %.4g\n", mat.Det(O)+0) // Adding zero removes the sign of -0.

	// Which measurements are best if we omit "x"

	/*{md}
	The Python code has a line for each measurement and all but the one for theta are
	commented out. All three are compared here. A greater determinant means that the
	states have more effect on the measurement.

	Gonum does not provide Gramians or a solver for Lyapunov equations, so the `gramian`
	function in the helper code below writes the equation as a system of linear
	equations.
	*/

	Ah := A.Slice(1, 4, 1, 4)
	for i, name := range []string{"v", "theta", "omega"} {
		Ch := mat.NewDense(1, 3, nil)
		Ch.Set(0, i, 1)
		fmt.Printf("Measuring %s\nObservability matrix:\n%.4g\nGramian determinant: %.6g\n",
			name, mat.Formatted(obsv(Ah, Ch)), mat.Det(gramian(Ah, Ch)))
	}
}

/*{md}
The code below is helper code only.
*/

// obsv returns the observability matrix of a system with a single output, which
// has rows c, ca, ca² and so on.
func obsv(a, c mat.Matrix) *mat.Dense {
	n, _ := a.Dims()
	o := mat.NewDense(n, n, nil)
	row := mat.DenseCopyOf(c)
	for i := range n {
		o.SetRow(i, mat.Row(nil, 0, row))
		var next mat.Dense
		next.Mul(row, a)
		row = &next
	}
	return o
}

// gramian returns the observability Gramian, w, of a stable system. It is the
// solution to
//
//	aᵀw + wa = -cᵀc
//
// which is solved as (I⊗aᵀ + aᵀ⊗I)vec(w) = -vec(cᵀc). The matrix has n⁴ elements
// for a system with n states, so this is only suitable for small systems.
func gramian(a, c mat.Matrix) *mat.Dense {
	n, _ := a.Dims()
	eye := mat.NewDiagDense(n, nil)
	for i := range n {
		eye.SetDiag(i, 1)
	}
	var lhs, right mat.Dense
	lhs.Kronecker(eye, a.T())
	right.Kronecker(a.T(), eye)
	lhs.Add(&lhs, &right)

	var cc mat.Dense
	cc.Mul(c.T(), c)
	cc.Scale(-1, &cc)

	w := mat.NewDense(n, n, nil)
	err := mat.NewVecDense(n*n, w.RawMatrix().Data).SolveVec(&lhs, mat.NewVecDense(n*n, cc.RawMatrix().Data))
	if err != nil {
		log.Fatal(err)
	}
	return w
}
