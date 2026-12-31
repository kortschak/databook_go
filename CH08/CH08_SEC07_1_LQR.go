//go:generate bash -c "rm -f CH08_SEC07_1_LQR*.{gif,png}"
//go:generate gd -o CH08_SEC07_1_LQR.md CH08_SEC07_1_LQR.go

package main

import (
	"fmt"
	"image"
	"image/color"
	"image/gif"
	"log"
	"math"
	"math/rand"
	"os"
	"slices"

	"github.com/kortschak/gd/show"
	drawimg "golang.org/x/image/draw"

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

		b = 1.0 // pendulum up (b=1)
	)

	A := mat.NewDense(4, 4, []float64{
		0, 1, 0, 0,
		0, -d / M, b * m * g / M, 0,
		0, 0, 0, 1,
		0, -b * d / (M * L), -b * (m + M) * g / (M * L), 0,
	})
	B := mat.NewDense(4, 1, []float64{0, 1 / M, 0, b / (M * L)})

	var eig mat.Eigen
	ok := eig.Factorize(A, mat.EigenNone)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	fmt.Printf("Eigenvalues: %.6f\n", eig.Values(nil))
	fmt.Printf("Determinant of controllability matrix: %.4f\n", mat.Det(ctrb(A, B)))

	// Design LQR Controller

	/*{md}
	Gonum does not provide control system design or a solver for Riccati equations. The
	`care` function in the helper code below finds the solution from the eigenvectors of
	the Hamiltonian matrix, using `mat.Eigen`. Python Control uses an ordered Schur
	decomposition, which also works when there are not enough independent eigenvectors.
	*/

	Q := mat.NewDiagDense(4, []float64{1, 1, 1, 1})
	const R = 0.0001
	K := care(A, B, Q, R)
	fmt.Printf("K = %.4f\n", mat.Formatted(K))

	// ODE RHS Function Definition
	pendcart := func(uf func(x []float64) float64) func(dst, x []float64) {
		return func(dst, x []float64) {
			u := uf(x)
			Sx, Cx := math.Sincos(x[2])
			D := m * L * L * (M + m*(1-Cx*Cx))
			dst[0] = x[1]
			dst[1] = (1/D)*(-m*m*L*L*g*Cx*Sx+m*L*L*(m*L*x[3]*x[3]*Sx-d*x[1])) + m*L*L*(1/D)*u
			dst[2] = x[3]
			dst[3] = (1/D)*((m+M)*m*g*L*Sx-m*L*Cx*(m*L*x[3]*x[3]*Sx-d*x[1])) - m*L*Cx*(1/D)*u
		}
	}

	// Simulate closed-loop system

	/*{md}
	Gonum does not provide an ODE solver, so the `odeint` function in the helper code
	below stands in for SciPy's.
	*/

	const (
		dt    = 0.001
		steps = 10000
		tol   = 1e-8
	)
	tspan := make([]float64, steps)
	for i := range tspan {
		tspan[i] = float64(i) * dt
	}
	x0 := []float64{-1, 0, math.Pi + 0.1, 0} // Initial condition
	wr := []float64{1, 0, math.Pi, 0}        // Reference position
	// control returns the control law with gain K.
	control := func(K *mat.Dense) func(x []float64) float64 {
		return func(x []float64) float64 {
			var u float64
			for i, k := range K.RawRowView(0) {
				u -= k * (x[i] - wr[i])
			}
			return u
		}
	}
	x := odeint(pendcart(control(K)), x0, tspan, tol)

	/*{md}
	The movie shows the pendulum with the same scale for both axes, so its length does
	not change as it moves. The `show` package does not have a function for animated
	images, so write the movie to a file and link to it.
	*/

	var movie gif.GIF
	for i := 0; i < steps; i += 100 {
		addFrame(&movie, x.At(i, 0), x.At(i, 2), L, M)
	}
	movie.Delay[len(movie.Delay)-1] = 200 // Pause before repeating.
	const movieFile = "CH08_SEC07_1_LQR.gif"
	writeGIF(movieFile, &movie)
	show.Markdown("> ![](" + movieFile + ")\n")

	labels := []string{"x", "v", "theta", "omega"}
	p := plot.New()
	p.X.Label.Text = "Time"
	p.Y.Label.Text = "State"
	p.Legend.YOffs = vg.Centimeter
	for j, name := range labels {
		l := line(tspan, mat.Col(nil, j, x), mplColors[j], 1.5)
		p.Add(l)
		p.Legend.Add(name, l)
	}
	img := vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	// Compare with many examples of Pole Placement

	/*{md}
	Only one gain gives each choice of poles when there is a single input, so
	Ackermann's formula in the `place` function below stands in for the method used by
	Python Control.

	The Python code calculates the cost for the LQR controller but does not plot it. It
	is the black line here, and the LQR states are black too. The Python code also sums
	the cost without the time step, 0.001, so the costs in its plot are 1000 times
	greater than these.
	*/

	// cost returns the cost up to each time for the trajectory x.
	cost := func(x *mat.Dense, u func(x []float64) float64) []float64 {
		sum := make([]float64, steps)
		var prev float64
		for i := range sum {
			row := x.RawRowView(i)
			e := mat.NewVecDense(len(wr), nil)
			e.SubVec(mat.NewVecDense(len(row), row), mat.NewVecDense(len(wr), wr))
			uk := u(row)
			j := mat.Inner(e, Q, e) + uk*uk*R
			if i != 0 {
				sum[i] = sum[i-1] + dt*(prev+j)/2
			}
			prev = j
		}
		return sum
	}

	states, costs := plot.New(), plot.New()
	states.X.Label.Text = "Time"
	states.Y.Label.Text = "State"
	costs.X.Label.Text = "Time"
	costs.Y.Label.Text = "Cost"
	const sample = 50 // Plot every 50th value.
	tPlot := every(sample, tspan)
	rnd := rand.New(rand.NewSource(1))
	lowest := math.Inf(1)
	for range 100 {
		poles := make([]float64, 4)
		for i := range poles {
			poles[i] = -0.5 - 3*rnd.Float64()
		}
		u := control(place(A, B, poles))
		x := odeint(pendcart(u), x0, tspan, tol)
		for j, col := range mplColors {
			states.Add(line(tPlot, every(sample, mat.Col(nil, j, x)), col, 0.4))
		}
		Jz := cost(x, u)
		costs.Add(line(tPlot, every(sample, Jz), color.Gray{Y: 128}, 1))
		lowest = math.Min(lowest, Jz[steps-1])
	}
	for j := range labels {
		states.Add(line(tPlot, every(sample, mat.Col(nil, j, x)), color.Black, 1))
	}
	JLQR := cost(x, control(K))
	costs.Add(line(tPlot, every(sample, JLQR), color.Black, 2))
	costs.Y.Min = 0

	fmt.Printf("Cost of LQR: %.3f\n", JLQR[steps-1])
	fmt.Printf("Lowest cost of pole placement: %.3f\n", lowest)

	for _, p := range []*plot.Plot{states, costs} {
		img := vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
		p.Draw(draw.New(img))
		show.PNG(img.Image(), "", "")
	}
}

/*{md}
The code below is helper code only.
*/

// ctrb returns the controllability matrix of a system with a single input,
// [b ab a²b ...].
func ctrb(a, b mat.Matrix) *mat.Dense {
	n, _ := a.Dims()
	c := mat.NewDense(n, n, nil)
	col := mat.DenseCopyOf(b)
	for j := range n {
		c.SetCol(j, mat.Col(nil, 0, col))
		var next mat.Dense
		next.Mul(a, col)
		col = &next
	}
	return c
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

// odeint returns the solution to dy/dt = rhs(y) with a row for each of the times
// in t, starting from y0 at t[0]. The rhs function must write the derivative of y
// into dst and must not modify y. Steps are taken using the Dormand-Prince 5(4)
// method with the step size chosen to keep the estimated error of each element of
// y within tol, relative to the greater of one and its magnitude.
func odeint(rhs func(dst, y []float64), y0, t []float64, tol float64) *mat.Dense {
	k := make([][]float64, len(dormandPrince))
	for i := range k {
		k[i] = make([]float64, len(y0))
	}
	y := slices.Clone(y0)
	next := make([]float64, len(y0))
	errs := make([]float64, len(y0))

	sol := mat.NewDense(len(t), len(y0), nil)
	sol.SetRow(0, y0)
	h := (t[1] - t[0]) / 100
	for i, end := range t[1:] {
		for now := t[i]; now < end; {
			// Do not step past the requested time.
			step := math.Min(h, end-now)
			if now+step == now {
				log.Fatalf("step size too small at t=%v", now)
			}

			// The final stage is evaluated at the fifth order solution
			// so next holds that solution at the end of the loop.
			for s, row := range dormandPrince {
				copy(next, y)
				for j, a := range row {
					floats.AddScaled(next, step*a, k[j])
				}
				rhs(k[s], next)
			}
			clear(errs)
			for s, e := range dormandPrinceErr {
				floats.AddScaled(errs, step*e, k[s])
			}

			var worst float64
			for j, e := range errs {
				scale := tol * math.Max(1, math.Abs(y[j]))
				worst = math.Max(worst, math.Abs(e)/scale)
			}
			if math.IsNaN(worst) {
				log.Fatalf("solution diverged at t=%v", now)
			}
			if worst <= 1 {
				y, next = next, y
				if step == end-now {
					now = end
				} else {
					now += step
				}
			}
			if worst > 1 || step == h {
				h = step * math.Min(5, math.Max(0.2, 0.9*math.Pow(worst, -0.2)))
			}
		}
		sol.SetRow(i+1, y)
	}
	return sol
}

// dormandPrince holds the stage coefficients of the Dormand-Prince method.
var dormandPrince = [][]float64{
	{},
	{1.0 / 5},
	{3.0 / 40, 9.0 / 40},
	{44.0 / 45, -56.0 / 15, 32.0 / 9},
	{19372.0 / 6561, -25360.0 / 2187, 64448.0 / 6561, -212.0 / 729},
	{9017.0 / 3168, -355.0 / 33, 46732.0 / 5247, 49.0 / 176, -5103.0 / 18656},
	{35.0 / 384, 0, 500.0 / 1113, 125.0 / 192, -2187.0 / 6784, 11.0 / 84},
}

// dormandPrinceErr holds the differences between the weights of the fifth and
// fourth order solutions.
var dormandPrinceErr = []float64{
	71.0 / 57600, 0, -71.0 / 16695, 71.0 / 1920, -17253.0 / 339200, 22.0 / 525, -1.0 / 40,
}

// addFrame adds a drawing of the cart at x and the pendulum at angle theta, which
// is zero when it hangs down, to movie.
func addFrame(movie *gif.GIF, x, theta, length, mass float64) {
	const (
		scale = 1.5 * vg.Centimeter // The size of one unit.

		xmin, xmax = -5.0, 5.0
		ymin, ymax = -0.5, 2.9

		wheel = 0.1 // radius
		ball  = 0.2 // radius
	)
	h := 0.5 * math.Sqrt(mass/5)
	w := 2 * h

	p := plot.New()
	p.HideAxes()
	p.X.Padding, p.Y.Padding = 0, 0 // Use the whole image so that the scale is exact.
	p.X.Min, p.X.Max = xmin, xmax
	p.Y.Min, p.Y.Max = ymin, ymax

	cart, err := plotter.NewPolygon(plotter.XYs{
		{X: x - w/2, Y: 2 * wheel}, {X: x + w/2, Y: 2 * wheel},
		{X: x + w/2, Y: 2*wheel + h}, {X: x - w/2, Y: 2*wheel + h},
	})
	if err != nil {
		log.Fatal(err)
	}
	cart.Color = color.Black
	y := 2*wheel + h/2
	sin, cos := math.Sincos(theta)
	end := plotter.XY{X: x + length*sin, Y: y - length*cos}
	p.Add(
		line([]float64{xmin, xmax}, []float64{0, 0}, color.Black, 1),
		cart,
		circles(color.Black, wheel*scale, plotter.XY{X: x - w/3, Y: wheel}, plotter.XY{X: x + w/3, Y: wheel}),
		line([]float64{x, end.X}, []float64{y, end.Y}, mplColors[0], 2),
		circles(color.RGBA{R: 255, A: 255}, ball*scale, end),
	)
	c := vgimg.New((xmax-xmin)*scale, (ymax-ymin)*scale)
	p.Draw(draw.New(c))

	img := c.Image()
	frame := image.NewPaletted(img.Bounds(), framePalette())
	drawimg.Draw(frame, frame.Bounds(), img, img.Bounds().Min, drawimg.Src)
	movie.Image = append(movie.Image, frame)
	movie.Delay = append(movie.Delay, 5) // Hundredths of a second.
}

func circles(col color.Color, radius vg.Length, at ...plotter.XY) *plotter.Scatter {
	s, err := plotter.NewScatter(plotter.XYs(at))
	if err != nil {
		log.Fatal(err)
	}
	s.GlyphStyle = draw.GlyphStyle{Color: col, Radius: radius, Shape: draw.CircleGlyph{}}
	return s
}

// framePalette returns the blends of white with the colors in a frame, and of
// those that touch, needed to draw anti-aliased shapes.
func framePalette() color.Palette {
	const steps = 32
	white := color.RGBA{R: 255, G: 255, B: 255, A: 255}
	black := color.RGBA{A: 255}
	red := color.RGBA{R: 255, A: 255}
	blue := color.RGBAModel.Convert(mplColors[0]).(color.RGBA)
	var p color.Palette
	for _, pair := range [][2]color.RGBA{
		{white, black}, {white, red}, {white, blue}, {black, blue}, {blue, red},
	} {
		mix := func(a, b uint8, i int) uint8 {
			return uint8((int(a)*(steps-1-i) + int(b)*i) / (steps - 1))
		}
		for i := range steps {
			p = append(p, color.RGBA{
				R: mix(pair[0].R, pair[1].R, i),
				G: mix(pair[0].G, pair[1].G, i),
				B: mix(pair[0].B, pair[1].B, i),
				A: 255,
			})
		}
	}
	return p
}

func writeGIF(path string, g *gif.GIF) {
	f, err := os.Create(path)
	if err != nil {
		log.Fatal(err)
	}
	err = gif.EncodeAll(f, g)
	if err != nil {
		log.Fatal(err)
	}
	err = f.Close()
	if err != nil {
		log.Fatal(err)
	}
}

// every returns every nth element of x, starting with the first.
func every(n int, x []float64) []float64 {
	var s []float64
	for i := 0; i < len(x); i += n {
		s = append(s, x[i])
	}
	return s
}

// place returns the gain, k, that gives a-bk the poles in p, for a system with a
// single input. It uses Ackermann's formula, k = [0 ... 0 1]c⁻¹φ(a), where c is
// the controllability matrix and φ is the polynomial that has p as its roots.
func place(a, b mat.Matrix, p []float64) *mat.Dense {
	n, _ := a.Dims()
	phi := mat.NewDense(n, n, nil)
	for i := range n {
		phi.Set(i, i, 1)
	}
	for _, v := range p {
		factor := mat.DenseCopyOf(a)
		for i := range n {
			factor.Set(i, i, factor.At(i, i)-v)
		}
		phi.Mul(phi, factor)
	}
	last := mat.NewDense(n, 1, nil)
	last.Set(n-1, 0, 1)
	var row mat.Dense
	err := row.Solve(ctrb(a, b).T(), last)
	if err != nil {
		log.Fatal(err)
	}
	var k mat.Dense
	k.Mul(row.T(), phi)
	return &k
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
