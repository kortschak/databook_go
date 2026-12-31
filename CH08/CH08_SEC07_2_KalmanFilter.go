//go:generate bash -c "rm -f CH08_SEC07_2_KalmanFilter*.png"
//go:generate gd -o CH08_SEC07_2_KalmanFilter.md CH08_SEC07_2_KalmanFilter.go

package main

import (
	"fmt"
	"image/color"
	"log"
	"math"
	"math/rand"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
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
	B := mat.NewDense(4, 1, []float64{0, 1 / M, 0, b / (M * L)})
	C := mat.NewDense(1, 4, []float64{1, 0, 0, 0}) // measure cart position, x

	var svd mat.SVD
	ok := svd.Factorize(obsv(A, C), mat.SVDNone)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	fmt.Println("Observability matrix rank:", svd.Rank(1e-15))

	/*{md}
	Gonum does not provide Kalman filter design. The gain is the solution to the same
	kind of Riccati equation as the LQR gain, with Aᵀ and Cᵀ in place of A and B. The
	`care` function in the helper code below solves it using the eigenvectors of the
	Hamiltonian matrix.
	*/

	// Specify disturbance and noise magnitude
	Vd := mat.NewDiagDense(4, []float64{1, 1, 1, 1}) // disturbance covariance
	const Vn = 1.0                                   // noise covariance

	// Build Kalman filter
	KfT := care(A.T(), C.T(), Vd, Vn)
	Kf := KfT.T()
	fmt.Printf("Kf =\n%.4f\n", mat.Formatted(Kf))

	// Augment system with additional inputs
	Baug := mat.NewDense(4, 5, nil) // [u I*wd]
	Baug.Augment(B, mat.NewDiagDense(4, []float64{1, 1, 1, 1}))

	AKf := mat.NewDense(4, 4, nil)
	AKf.Mul(Kf, C)
	AKf.Sub(A, AKf)
	BKf := mat.NewDense(4, 2, nil) // [u y]
	BKf.Augment(B, Kf)

	// Estimate linearized system in "down" position (Gantry crane)
	const (
		dt    = 0.01
		steps = 5000
	)
	rnd := rand.New(rand.NewSource(1))
	t := make([]float64, steps)
	uAug := mat.NewDense(steps, 5, nil)
	for i := range t {
		t[i] = float64(i) * dt
		for j := range 4 {
			uAug.Set(i, j+1, math.Sqrt(Vd.At(j, j))*rnd.NormFloat64()) // random disturbance
		}
	}
	uAug.Set(100, 0, 20/dt)   // positive impulse
	uAug.Set(1500, 0, -20/dt) // negative impulse

	/*{md}
	The Python code simulates the system twice, once for the true state and once for the
	noisy measurement. The noise does not affect the state, so the system is only
	simulated once here and the noise is added to the position.
	*/

	xtrue := lsim(A, Baug, uAug, dt) // true state
	y := mat.Col(nil, 0, xtrue)      // noisy measurement
	uKf := mat.NewDense(steps, 2, nil)
	for i := range y {
		y[i] += math.Sqrt(Vn) * rnd.NormFloat64() // random noise
		uKf.SetRow(i, []float64{uAug.At(i, 0), y[i]})
	}
	xhat := lsim(AKf, BKf, uKf, dt) // state estimate

	x := mat.Col(nil, 0, xtrue)
	est := mat.Col(nil, 0, xhat)
	fmt.Printf("RMS error of measured position: %.3f\n", floats.Distance(y, x, 2)/math.Sqrt(steps))
	fmt.Printf("RMS error of estimated position: %.3f\n", floats.Distance(est, x, 2)/math.Sqrt(steps))

	p := plot.New()
	p.Legend.Top = true
	for _, s := range []struct {
		name string
		y    []float64
		col  color.Color
	}{
		{"y (measured)", y, color.Gray{Y: 128}},
		{"y (no noise)", x, color.Black},
		{"y (KF estimate)", est, color.RGBA{G: 114, B: 189, A: 255}},
	} {
		l := line(t, s.y, s.col, 1)
		p.Add(l)
		p.Legend.Add(s.name, l)
	}
	img := vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	p = plot.New()
	p.Legend.Top = true
	labels := []string{"x", "v", "theta", "omega"}
	for _, s := range []struct {
		x      *mat.Dense
		suffix string
		width  vg.Length
		dashes []vg.Length
	}{
		{x: xtrue, width: 0.8},
		{x: xhat, suffix: "_hat", width: 1.5, dashes: []vg.Length{4, 2}},
	} {
		for j, name := range labels {
			l := line(t, mat.Col(nil, j, s.x), mplColors[j], s.width)
			l.LineStyle.Dashes = s.dashes
			p.Add(l)
			p.Legend.Add(name+s.suffix, l)
		}
	}
	img = vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")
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

// care returns the gain, k = bᵀx/r, for a system with a single input, where x is
// the stabilizing solution to the continuous-time algebraic Riccati equation
//
//	aᵀx + xa - xbbᵀx/r + q = 0
//
// The columns of [I; x] span the space of the eigenvectors of the Hamiltonian matrix
// that have eigenvalues with negative real parts.
func care(a, b, q mat.Matrix, r float64) *mat.Dense {
	n, _ := a.Dims()
	h := mat.NewDense(2*n, 2*n, nil)
	h.Slice(0, n, 0, n).(*mat.Dense).Copy(a)
	bb := h.Slice(0, n, n, 2*n).(*mat.Dense)
	bb.Mul(b, b.T())
	bb.Scale(-1/r, bb)
	h.Slice(n, 2*n, 0, n).(*mat.Dense).Scale(-1, q)
	h.Slice(n, 2*n, n, 2*n).(*mat.Dense).Scale(-1, a.T())

	var eig mat.Eigen
	ok := eig.Factorize(h, mat.EigenRight)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	var vecs mat.CDense
	eig.VectorsTo(&vecs)

	// The real and imaginary parts of a vector span the same space as it
	// and its conjugate do.
	basis := mat.NewDense(2*n, n, nil)
	var j int
	for i, v := range eig.Values(nil) {
		if real(v) >= 0 || imag(v) < 0 {
			continue
		}
		width := 1
		if imag(v) != 0 {
			width = 2
		}
		if j+width > n {
			log.Fatal("too many stable eigenvalues")
		}
		for row := range 2 * n {
			basis.Set(row, j, real(vecs.At(row, i)))
			if width == 2 {
				basis.Set(row, j+1, imag(vecs.At(row, i)))
			}
		}
		j += width
	}
	if j != n {
		log.Fatalf("found %d stable eigenvalues, want %d", j, n)
	}

	// Solve x*upper = lower.
	var xT mat.Dense
	err := xT.Solve(basis.Slice(0, n, 0, n).T(), basis.Slice(n, 2*n, 0, n).T())
	if err != nil {
		log.Fatal(err)
	}
	var k mat.Dense
	k.Mul(b.T(), xT.T())
	k.Scale(1/r, &k)
	return &k
}

// lsim returns the state of the system dx/dt = ax + bu, with a row for each row of
// u. The state starts at zero, and the inputs change linearly over each time step,
// dt. The solution is exact for these inputs, apart from rounding error.
func lsim(a, b, u *mat.Dense, dt float64) *mat.Dense {
	n, m := b.Dims()
	steps, _ := u.Dims()

	// Treat the inputs and their slopes as states during each step.
	aug := mat.NewDense(n+2*m, n+2*m, nil)
	aug.Slice(0, n, 0, n).(*mat.Dense).Scale(dt, a)
	aug.Slice(0, n, n, n+m).(*mat.Dense).Scale(dt, b)
	for i := range m {
		aug.Set(n+i, n+m+i, 1)
	}
	var exp mat.Dense
	exp.Exp(aug)
	step := exp.Slice(0, n, 0, n+2*m)

	x := mat.NewDense(steps, n, nil)
	z := mat.NewVecDense(n+2*m, nil)
	for i := range steps - 1 {
		copy(z.RawVector().Data, x.RawRowView(i))
		copy(z.RawVector().Data[n:], u.RawRowView(i))
		floats.SubTo(z.RawVector().Data[n+m:], u.RawRowView(i+1), u.RawRowView(i))
		mat.NewVecDense(n, x.RawRowView(i+1)).MulVec(step, z)
	}
	return x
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

// mplColors holds the first of Matplotlib's default colors.
var mplColors = []color.Color{
	color.RGBA{R: 31, G: 119, B: 180, A: 255},
	color.RGBA{R: 255, G: 127, B: 14, A: 255},
	color.RGBA{R: 44, G: 160, B: 44, A: 255},
	color.RGBA{R: 214, G: 39, B: 40, A: 255},
}
