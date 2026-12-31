//go:generate bash -c "rm -f CH09_SEC02_1_GramianPlot*.png"
//go:generate gd -o CH09_SEC02_1_GramianPlot.md CH09_SEC02_1_GramianPlot.go

package main

import (
	"cmp"
	"fmt"
	"image"
	"image/color"
	"log"
	"math"
	"slices"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	A := mat.NewDense(2, 2, []float64{
		-0.75, 1,
		-0.3, -0.75,
	})
	B := mat.NewDense(2, 1, []float64{2, 1})
	C := mat.NewDense(1, 2, []float64{1, 2})

	/*{md}
	Gonum does not provide Gramians or a solver for Lyapunov equations, so the `gramian`
	function in the helper code below writes the equation as a system of linear
	equations.
	*/

	Wc := gramian(A.T(), B.T()) // Controllability Gramian
	Wo := gramian(A, C)         // Observability Gramian

	/*{md}
	Gonum also has no function to balance a system. The Python code uses one and then
	finds the transform matrix as well. Here, the matrix is found first and is used to
	balance the Gramians.
	*/

	// Manually compute transform matrix for balanced Gramians
	T := balance(Wc, Wo)
	var Ti mat.Dense
	err := Ti.Inverse(T)
	if err != nil {
		log.Fatal(err)
	}
	BWc := clean(product(&Ti, Wc, Ti.T())) // Balanced Gramians
	BWo := clean(product(T.T(), Wo, T))
	fmt.Printf("Wc =\n%.4f\n\nWo =\n%.4f\n\n", mat.Formatted(Wc), mat.Formatted(Wo))
	fmt.Printf("T =\n%.4f\n\n", mat.Formatted(T))
	fmt.Printf("Balanced Wc =\n%.4f\n\nBalanced Wo =\n%.4f\n",
		mat.Formatted(BWc), mat.Formatted(BWo))

	/*{md}
	## Plot Gramians

	The first plot is the one in the book and the Python code. The controllability
	Gramian is red, the observability Gramian is blue and the balanced Gramians are
	purple. The dashed line is the unit circle.
	*/

	red := color.NRGBA{R: 255, A: 255}
	blue := color.NRGBA{B: 255, A: 255}
	purple := color.NRGBA{R: 89, B: 89, A: 255}

	show.PNG(plotEllipses([]ellipse{
		{m: elementSqrt(Wc), line: red, fill: color.NRGBA{R: 255, A: 191}},
		{m: elementSqrt(Wo), line: blue, fill: color.NRGBA{B: 255, A: 191}},
		{m: product(&Ti, elementSqrt(BWc), T), line: purple, fill: color.NRGBA{R: 128, B: 128, A: 64}},
	}), "", "")

	/*{md}
	The book describes the red ellipse as the points Wc^½x for all x with a length of
	one, but the plot uses the square root of each element of Wc, which is not the
	square root of the matrix. The second plot uses the matrix square roots. The
	ellipses are wider and their axes are at different angles.

	The balanced Gramian is drawn here in the balanced coordinates. It is diagonal, so
	the axes of the ellipse are the coordinate axes.
	*/

	show.PNG(plotEllipses([]ellipse{
		{m: matrixSqrt(Wc), line: red, fill: color.NRGBA{R: 255, A: 191}},
		{m: matrixSqrt(Wo), line: blue, fill: color.NRGBA{B: 255, A: 191}},
		{m: elementSqrt(BWc), line: purple, fill: color.NRGBA{R: 128, B: 128, A: 64}},
	}), "", "")
}

/*{md}
The code below is helper code only.
*/

// gramian returns the observability Gramian, w, of a stable continuous-time system.
// It is the solution to
//
//	aᵀw + wa = -cᵀc
//
// which is solved as (I⊗aᵀ + aᵀ⊗I)vec(w) = -vec(cᵀc). The matrix has n⁴ elements
// for a system with n states, so this is only suitable for small systems. The
// controllability Gramian is found by passing aᵀ and bᵀ.
func gramian(a, c mat.Matrix) *mat.Dense {
	n, _ := a.Dims()
	eye := mat.NewDiagDense(n, nil)
	for i := range n {
		eye.SetDiag(i, 1)
	}
	var lhs, term mat.Dense
	lhs.Kronecker(eye, a.T())
	term.Kronecker(a.T(), eye)
	lhs.Add(&lhs, &term)

	var cc mat.Dense
	cc.Mul(c.T(), c)
	cc.Scale(-1, &cc)

	var w mat.VecDense
	err := w.SolveVec(&lhs, mat.NewVecDense(n*n, cc.RawMatrix().Data))
	if err != nil {
		log.Fatal(err)
	}
	return mat.NewDense(n, n, w.RawVector().Data)
}

// balance returns the transform, t, for which t⁻¹*wc*t⁻ᵀ and tᵀ*wo*t are equal and
// diagonal. The columns of t are scaled eigenvectors of wc*wo, in decreasing order of
// their eigenvalues, with positive elements in the first row.
func balance(wc, wo *mat.Dense) *mat.Dense {
	var w mat.Dense
	w.Mul(wc, wo)
	var eig mat.Eigen
	ok := eig.Factorize(&w, mat.EigenRight)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	// The eigenvalues are real because wc and wo are positive definite.
	var vecs mat.CDense
	eig.VectorsTo(&vecs)
	vals := eig.Values(nil)
	order := make([]int, len(vals))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(i, j int) int {
		return cmp.Compare(real(vals[j]), real(vals[i]))
	})
	n := len(vals)
	tu := mat.NewDense(n, n, nil)
	tu.Apply(func(i, j int, _ float64) float64 {
		// Resolve sign ambiguity of eigenvectors
		return math.Copysign(1, real(vecs.At(0, order[j]))) * real(vecs.At(i, order[j]))
	}, tu)

	var tui mat.Dense
	err := tui.Inverse(tu)
	if err != nil {
		log.Fatal(err)
	}
	sigC := product(&tui, wc, tui.T())
	sigO := product(tu.T(), wo, tu)
	tu.Apply(func(_, j int, v float64) float64 {
		return v * math.Pow(sigC.At(j, j)/sigO.At(j, j), 0.25)
	}, tu)
	return tu
}

// clean returns a copy of a with elements that are only rounding error set to zero.
func clean(a *mat.Dense) *mat.Dense {
	tol := 1e-14 * mat.Norm(a, 2)
	var m mat.Dense
	m.Apply(func(_, _ int, v float64) float64 {
		if math.Abs(v) < tol {
			return 0
		}
		return v
	}, a)
	return &m
}

// ellipse is the image of the unit circle under m.
type ellipse struct {
	m          mat.Matrix
	line, fill color.Color
}

// plotEllipses returns an image of the ellipses and the unit circle.
func plotEllipses(ellipses []ellipse) image.Image {
	const points = 629
	circle := mat.NewDense(2, points, nil)
	for j := range points {
		y, x := math.Sincos(2 * math.Pi * float64(j) / (points - 1))
		circle.Set(0, j, x)
		circle.Set(1, j, y)
	}

	p := plot.New()
	p.X.Label.Text = "x1"
	p.Y.Label.Text = "x2"
	unit := line(circle.RawRowView(0), circle.RawRowView(1), color.Black, 1.5)
	unit.LineStyle.Dashes = []vg.Length{6, 3}
	p.Add(unit)
	for _, e := range ellipses {
		var pts mat.Dense
		pts.Mul(e.m, circle)
		poly, err := plotter.NewPolygon(slicesToXYs(pts.RawRowView(0), pts.RawRowView(1)))
		if err != nil {
			log.Fatal(err)
		}
		poly.Color = e.fill
		poly.LineStyle.Color = e.line
		poly.LineStyle.Width = 1.5
		p.Add(poly)
	}
	p.X.Min, p.X.Max = -2.3, 2.3
	p.Y.Min, p.Y.Max = -2.3, 2.3
	img := vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
	p.Draw(draw.New(img))
	return img.Image()
}

func line(x, y []float64, col color.Color, width vg.Length) *plotter.Line {
	l, err := plotter.NewLine(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	l.LineStyle.Width = width
	return l
}

func slicesToXYs(x, y []float64) plotter.XYs {
	if len(x) != len(y) {
		log.Fatalf("mismatched data lengths %d != %d", len(x), len(y))
	}
	xy := make(plotter.XYs, len(x))
	for i := range x {
		xy[i] = plotter.XY{X: x[i], Y: y[i]}
	}
	return xy
}

// elementSqrt returns the square root of each element of a.
func elementSqrt(a *mat.Dense) *mat.Dense {
	var m mat.Dense
	m.Apply(func(_, _ int, v float64) float64 { return math.Sqrt(v) }, a)
	return &m
}

// matrixSqrt returns the symmetric matrix that gives a when multiplied by itself. The
// matrix a must be symmetric and positive definite.
func matrixSqrt(a *mat.Dense) *mat.Dense {
	n, _ := a.Dims()
	sym := mat.NewSymDense(n, nil)
	for i := range n {
		for j := i; j < n; j++ {
			sym.SetSym(i, j, a.At(i, j))
		}
	}
	var eig mat.EigenSym
	ok := eig.Factorize(sym, true)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	vals := eig.Values(nil)
	for i, v := range vals {
		vals[i] = math.Sqrt(v)
	}
	var vecs mat.Dense
	eig.VectorsTo(&vecs)
	return product(&vecs, mat.NewDiagDense(n, vals), vecs.T())
}

func product(a, b, c mat.Matrix) *mat.Dense {
	var m mat.Dense
	m.Product(a, b, c)
	return &m
}
