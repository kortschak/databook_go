//go:generate bash -c "rm -f CH06_SEC06_1_NNLorenz*.png"
//go:generate gd -o CH06_SEC06_1_NNLorenz.md CH06_SEC06_1_NNLorenz.go

package main

import (
	"fmt"
	"image/color"
	"log"
	"math"
	"math/rand"
	"slices"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/optimize"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/plotutil"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	// Simulate the Lorenz System
	const (
		dt    = 0.01
		steps = 800
		beta  = 8.0 / 3
		sigma = 10
		rho   = 28

		trajectories = 100
	)
	rnd := rand.New(rand.NewSource(1))

	t := floats.Span(make([]float64, steps+1), 0, steps*dt)
	lorenzDeriv := func(dst, y []float64) {
		dst[0] = sigma * (y[1] - y[0])
		dst[1] = y[0]*(rho-y[2]) - y[1]
		dst[2] = y[0]*y[1] - beta*y[2]
	}

	/*{md}
	Gonum does not provide an ODE solver, so the `odeint` function in the helper code
	below stands in for SciPy's. Gonum does not provide 3D plots either, so the axes
	are drawn by a plotter in the helper code and the trajectories are projected onto
	the plane of the plot. There is no perspective, unlike in Matplotlib's 3D plots.
	*/

	randomStart := func() []float64 {
		x0 := make([]float64, 3)
		for i := range x0 {
			x0[i] = -15 + 30*rnd.Float64()
		}
		return x0
	}
	nnInput := mat.NewDense(trajectories*steps, 3, nil)
	nnOutput := mat.NewDense(trajectories*steps, 3, nil)
	starts := mat.NewDense(trajectories, 3, nil)
	var paths []*mat.Dense
	for j := range trajectories {
		x0 := randomStart()
		starts.SetRow(j, x0)
		x := odeint(lorenzDeriv, x0, t, 1e-10)
		nnInput.Slice(j*steps, (j+1)*steps, 0, 3).(*mat.Dense).Copy(x.Slice(0, steps, 0, 3))
		nnOutput.Slice(j*steps, (j+1)*steps, 0, 3).(*mat.Dense).Copy(x.Slice(1, steps+1, 0, 3))
		paths = append(paths, x)
	}

	look := around(-113, 18, paths...)
	p := plot.New()
	p.HideAxes()
	p.Add(frame{look})
	for j, x := range paths {
		p.Add(line(look.projectRows(x), plotutil.DefaultColors[j%len(plotutil.DefaultColors)], 0.5))
	}
	p.Add(scatter(look.projectRows(starts), red, 2.5, draw.CircleGlyph{}))
	img := vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	// Neural Net

	/*{md}
	The network learns to find the state of the system from its state 0.01 time units
	before. Training it fails with an error in the Python code. That code also uses a
	loss that is only suitable for classification, and has ten outputs where there
	are three variables. This network has the layers that the Python code describes,
	except that there are three outputs, and the loss is the mean squared error.

	Gonum does not provide neural networks, so the layers and their gradients are in
	the helper code below. There are few enough weights for the network to be trained
	with `optimize.BFGS`, instead of by stochastic gradient descent. Each step uses
	all the training data, which is every twentieth sample. The other samples are used to
	test the network. They are from the same trajectories, so the new trajectories at the
	end are a better test. The variables are scaled to between -1 and 1 for the network,
	and the errors given are for the original variables.
	*/

	const every = 20
	trainIn, testIn := split(nnInput, every)
	trainOut, testOut := split(nnOutput, every)

	net := newNetwork(rnd, trainIn, trainOut, 10)
	fmt.Printf("Mean squared error before training: %.3g\n", meanSquared(net.predict(testIn), testOut))
	net.train(trainIn, trainOut, 2000)
	fmt.Printf("Mean squared error, training data:  %.3g\n", meanSquared(net.predict(trainIn), trainOut))
	fmt.Printf("Mean squared error, test data:      %.3g\n", meanSquared(net.predict(testIn), testOut))
	fmt.Printf("Mean squared change in one step:    %.3g\n", meanSquared(testIn, testOut))

	/*{md}
	The Python code ends here. As in the book, the network can predict a trajectory
	from its start, by using each output as the next input. These are the variables
	for two new trajectories, with the solution of the equations in blue and the
	prediction of the network in dashed orange. Each prediction starts from the last, so
	small errors in the prediction grow with time.
	*/

	var plots []*plot.Plot
	for range 2 {
		x0 := randomStart()
		want := odeint(lorenzDeriv, x0, t, 1e-10)
		got := mat.NewDense(len(t), 3, nil)
		got.SetRow(0, x0)
		for i := range steps {
			got.SetRow(i+1, net.predict(got.Slice(i, i+1, 0, 3)).RawRowView(0))
		}
		for j, name := range []string{"x", "y", "z"} {
			p := plot.New()
			p.X.Label.Text = "t"
			p.Y.Label.Text = name
			predicted := line(slicesToXYs(t, mat.Col(nil, j, got)), mplOrange, 1.5)
			predicted.LineStyle.Dashes = []vg.Length{4, 2}
			p.Add(line(slicesToXYs(t, mat.Col(nil, j, want)), mplBlue, 1.5), predicted)
			plots = append(plots, p)
		}
	}
	img = vgimg.New(24*vg.Centimeter, 14*vg.Centimeter)
	drawTiles(draw.New(img), 3, plots...)
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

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

// around returns the view of the box that surrounds all the points in the rows of
// paths, seen from the given azimuth and elevation.
func around(azim, elev float64, paths ...*mat.Dense) view {
	v := view{azim: azim, elev: elev}
	for i := range v.min {
		v.min[i], v.max[i] = math.Inf(1), math.Inf(-1)
		for _, x := range paths {
			col := x.ColView(i)
			v.min[i] = math.Min(v.min[i], mat.Min(col))
			v.max[i] = math.Max(v.max[i], mat.Max(col))
		}
		pad := (v.max[i] - v.min[i]) / 20
		v.min[i] -= pad
		v.max[i] += pad
	}
	return v
}

// view is a projection onto the plane of a plot of the box with corners min and
// max. The box is drawn as a cube with sides of length one centered on the
// origin, seen from a great distance. The azimuth and elevation of the viewer
// are in degrees and are measured as they are by Matplotlib.
type view struct {
	min, max   [3]float64
	azim, elev float64
}

// project returns the position of pt in the plane of the plot, and its distance
// from the center of the box towards the viewer.
func (v view) project(pt [3]float64) (at plotter.XY, near float64) {
	for i := range pt {
		pt[i] = (pt[i]-v.min[i])/(v.max[i]-v.min[i]) - 0.5
	}
	sinA, cosA := math.Sincos(v.azim * math.Pi / 180)
	sinE, cosE := math.Sincos(v.elev * math.Pi / 180)
	out := pt[0]*cosA + pt[1]*sinA
	at.X = pt[1]*cosA - pt[0]*sinA
	at.Y = pt[2]*cosE - out*sinE
	return at, out*cosE + pt[2]*sinE
}

// projectRows returns the positions of the points in the rows of x.
func (v view) projectRows(x *mat.Dense) plotter.XYs {
	rows, _ := x.Dims()
	xy := make(plotter.XYs, rows)
	for i := range xy {
		xy[i], _ = v.project([3]float64(x.RawRowView(i)))
	}
	return xy
}

// frame is a plotter that draws the axes of a view, with grid lines on the three
// sides of the box that are farthest from the viewer.
type frame struct {
	view
}

var (
	_ plot.Plotter    = frame{}
	_ plot.DataRanger = frame{}
)

func (f frame) Plot(c draw.Canvas, p *plot.Plot) {
	trX, trY := p.Transforms(&c)
	point := func(pt [3]float64) vg.Point {
		at, _ := f.project(pt)
		return vg.Point{X: trX(at.X), Y: trY(at.Y)}
	}

	// Find the sides that are nearest to and farthest from the viewer.
	near, far := f.max, f.min
	for i := range near {
		pt := f.min
		_, low := f.project(pt)
		pt[i] = f.max[i]
		_, high := f.project(pt)
		if high < low {
			near[i], far[i] = far[i], near[i]
		}
	}

	grid := draw.LineStyle{Color: color.Gray{Y: 200}, Width: vg.Points(0.5)}
	edge := draw.LineStyle{Color: color.Black, Width: vg.Points(0.5)}
	for i := range f.min {
		// Label the edges at the bottom of the box nearest to the viewer,
		// and the vertical edge on the right.
		label := near
		label[2] = f.min[2]
		if i == 2 {
			label = near
			label[0] = far[0]
			other := near
			other[1] = far[1]
			if point(other).X > point(label).X {
				label = other
			}
		}
		from, to := label, label
		from[i], to[i] = f.min[i], f.max[i]

		// Draw grid lines at the ticks and at the edges of the sides.
		lines := []plot.Tick{{Value: f.min[i]}, {Value: f.max[i]}}
		for _, t := range (plot.DefaultTicks{}).Ticks(f.min[i], f.max[i]) {
			if !t.IsMinor() && f.min[i] <= t.Value && t.Value <= f.max[i] {
				lines = append(lines, t)
			}
		}
		for _, t := range lines {
			for j := range f.min {
				if j == i {
					continue
				}
				from, to := far, far
				from[i], to[i] = t.Value, t.Value
				from[j], to[j] = f.min[j], f.max[j]
				c.StrokeLine2(grid, point(from).X, point(from).Y, point(to).X, point(to).Y)
			}

			// Put the label outside the box.
			label[i] = t.Value
			at := point(label)
			style := p.X.Tick.Label
			if i == 2 {
				style.XAlign, style.YAlign = draw.XLeft, draw.YCenter
				at.X += vg.Points(5)
			} else {
				inside := label
				inside[1-i] = far[1-i]
				style.XAlign, style.YAlign = draw.XRight, draw.YTop
				gap := vg.Points(-4)
				if at.X > point(inside).X {
					style.XAlign = draw.XLeft
					gap = -gap
				}
				at.X += gap
				at.Y -= vg.Points(3)
			}
			c.FillText(style, at, t.Label)
		}
		c.StrokeLine2(edge, point(from).X, point(from).Y, point(to).X, point(to).Y)
	}
}

// DataRange returns a range that has room for the box and its labels.
func (f frame) DataRange() (xmin, xmax, ymin, ymax float64) {
	return -0.9, 0.9, -0.9, 0.9
}

func line(xy plotter.XYs, col color.Color, width vg.Length) *plotter.Line {
	l, err := plotter.NewLine(xy)
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	l.LineStyle.Width = width
	return l
}

func scatter(xy plotter.XYs, col color.Color, radius vg.Length, glyph draw.GlyphDrawer) *plotter.Scatter {
	s, err := plotter.NewScatter(xy)
	if err != nil {
		log.Fatal(err)
	}
	s.GlyphStyle = draw.GlyphStyle{Color: col, Radius: radius, Shape: glyph}
	return s
}

var red = color.RGBA{R: 255, A: 255}

// split returns every nth row of a, and the other rows.
func split(a *mat.Dense, n int) (nth, others *mat.Dense) {
	rows, cols := a.Dims()
	nth = mat.NewDense((rows+n-1)/n, cols, nil)
	others = mat.NewDense(rows-(rows+n-1)/n, cols, nil)
	for i := range rows {
		if i%n == 0 {
			nth.SetRow(i/n, a.RawRowView(i))
		} else {
			others.SetRow(i-i/n-1, a.RawRowView(i))
		}
	}
	return nth, others
}

// network is a neural network with two hidden layers and a linear output layer.
type network struct {
	// weights holds the weights of all the layers, one after another, and
	// layers holds the same weights as a matrix for each layer. There is a
	// column for each output of the layer, and the last row is the biases.
	weights []float64
	layers  []*mat.Dense

	sizes []int // The number of inputs, then the number of nodes in each layer.

	in, out scaling
}

// newNetwork returns a network with random weights and the given number of nodes
// in each hidden layer, and with inputs and outputs that are scaled to suit x and
// y.
func newNetwork(rnd *rand.Rand, x, y *mat.Dense, hidden int) *network {
	_, in := x.Dims()
	_, out := y.Dims()
	sizes := []int{in, hidden, hidden, out}
	n := &network{sizes: sizes, in: fitScaling(x), out: fitScaling(y)}
	var total int
	for i, outputs := range sizes[1:] {
		total += (sizes[i] + 1) * outputs
	}
	n.weights = make([]float64, total)
	for i := range n.weights {
		n.weights[i] = rnd.NormFloat64()
	}
	n.layers = asLayers(n.weights, sizes)
	return n
}

// scaling is a linear scaling of each column of a matrix.
type scaling struct {
	mid, half []float64
}

// fitScaling returns the scaling that gives the columns of x a range from -1 to 1.
func fitScaling(x *mat.Dense) scaling {
	_, cols := x.Dims()
	s := scaling{mid: make([]float64, cols), half: make([]float64, cols)}
	for j := range cols {
		lo, hi := mat.Min(x.ColView(j)), mat.Max(x.ColView(j))
		s.mid[j], s.half[j] = (hi+lo)/2, (hi-lo)/2
	}
	return s
}

func (s scaling) apply(x mat.Matrix) *mat.Dense {
	var dst mat.Dense
	dst.Apply(func(_, j int, v float64) float64 { return (v - s.mid[j]) / s.half[j] }, x)
	return &dst
}

func (s scaling) invert(x mat.Matrix) *mat.Dense {
	var dst mat.Dense
	dst.Apply(func(_, j int, v float64) float64 { return v*s.half[j] + s.mid[j] }, x)
	return &dst
}

// predict returns the outputs of the network for each row of x.
func (n *network) predict(x mat.Matrix) *mat.Dense {
	_, _, out := forward(n.layers, n.in.apply(x))
	return n.out.invert(out)
}

// forward returns the inputs to each layer for the rows of x, their products with
// the weights, and the output of the last layer. Each input ends with a column of
// ones, which are multiplied by the biases.
func forward(layers []*mat.Dense, x *mat.Dense) (inputs, products []*mat.Dense, out *mat.Dense) {
	out = x
	for i, w := range layers {
		in := withOnes(out)
		product := new(mat.Dense)
		product.Mul(in, w)
		inputs = append(inputs, in)
		products = append(products, product)
		out = product
		if i < len(activations) {
			out = new(mat.Dense)
			out.Apply(func(_, _ int, v float64) float64 { return activations[i].f(v) }, product)
		}
	}
	return inputs, products, out
}

// withOnes returns x with a column of ones added on the right.
func withOnes(x *mat.Dense) *mat.Dense {
	rows, cols := x.Dims()
	dst := mat.NewDense(rows, cols+1, nil)
	for i := range rows {
		row := dst.RawRowView(i)
		copy(row, x.RawRowView(i))
		row[cols] = 1
	}
	return dst
}

// activations holds the functions applied to the outputs of the hidden layers,
// which are MATLAB's logsig and radbas, and their derivatives.
var activations = []struct {
	f, deriv func(v float64) float64
}{
	{
		f: logsig,
		deriv: func(v float64) float64 {
			y := logsig(v)
			return y * (1 - y)
		},
	},
	{
		f:     func(v float64) float64 { return math.Exp(-v * v) },
		deriv: func(v float64) float64 { return -2 * v * math.Exp(-v*v) },
	},
}

func logsig(v float64) float64 { return 1 / (1 + math.Exp(-v)) }

// train changes the weights of the network to minimize the mean squared error of
// its scaled outputs for the inputs in the rows of x, which should be the rows of
// y. It stops after the given number of iterations.
func (n *network) train(x, y *mat.Dense, iterations int) {
	scaledX, scaledY := n.in.apply(x), n.out.apply(y)
	// The error and gradient are wanted for the same weights, so find both at once.
	var last []float64
	var loss float64
	grad := make([]float64, len(n.weights))
	eval := func(w []float64) {
		if last == nil || !floats.Equal(w, last) {
			last = append(last[:0], w...)
			loss = gradient(asLayers(grad, n.sizes), asLayers(w, n.sizes), scaledX, scaledY)
		}
	}
	problem := optimize.Problem{
		Func: func(w []float64) float64 {
			eval(w)
			return loss
		},
		Grad: func(dst, w []float64) {
			eval(w)
			copy(dst, grad)
		},
	}
	settings := &optimize.Settings{MajorIterations: iterations, Converger: optimize.NeverTerminate{}}
	res, err := optimize.Minimize(problem, n.weights, settings, &optimize.BFGS{})
	if err != nil {
		log.Fatal(err)
	}
	copy(n.weights, res.X)
}

// asLayers returns the matrices of weights for layers with the given sizes, which
// begin with the number of inputs. The matrices share their elements with w.
func asLayers(w []float64, sizes []int) []*mat.Dense {
	var layers []*mat.Dense
	for i, out := range sizes[1:] {
		n := (sizes[i] + 1) * out
		layers = append(layers, mat.NewDense(sizes[i]+1, out, w[:n]))
		w = w[n:]
	}
	return layers
}

// gradient sets grad to the derivatives of the mean squared error with respect to
// the weights of the layers, for the inputs in the rows of x, which should give
// the rows of y. It returns the mean squared error.
func gradient(grad, layers []*mat.Dense, x, y *mat.Dense) float64 {
	inputs, products, out := forward(layers, x)
	rows, cols := y.Dims()

	// d is the derivatives with respect to the products of the layer.
	d := new(mat.Dense)
	d.Sub(out, y)
	d.Scale(2/float64(rows*cols), d)
	loss := meanSquared(out, y)
	for i := len(layers) - 1; ; i-- {
		grad[i].Mul(inputs[i].T(), d)
		if i == 0 {
			return loss
		}
		in, nodes := layers[i].Dims()
		next := new(mat.Dense)
		next.Mul(d, layers[i].Slice(0, in-1, 0, nodes).T()) // Leave out the biases, since their inputs are always one.
		next.Apply(func(r, c int, v float64) float64 {
			return v * activations[i-1].deriv(products[i-1].At(r, c))
		}, next)
		d = next
	}
}

// meanSquared returns the mean of the squares of the elements of a-b.
func meanSquared(a, b *mat.Dense) float64 {
	var diff mat.Dense
	diff.Sub(a, b)
	norm := mat.Norm(&diff, 2)
	r, c := diff.Dims()
	return norm * norm / float64(r*c)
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

var mplBlue = color.RGBA{R: 31, G: 119, B: 180, A: 255}

var mplOrange = color.RGBA{R: 255, G: 127, B: 14, A: 255}

// drawTiles draws the plots in p to dc as a grid with the given number of
// columns.
func drawTiles(dc draw.Canvas, cols int, p ...*plot.Plot) {
	tiles := draw.Tiles{
		Rows: (len(p) + cols - 1) / cols, Cols: cols,
		PadX: 5 * vg.Millimeter, PadY: 5 * vg.Millimeter,
	}
	for i, p := range p {
		p.Draw(tiles.At(dc, i%cols, i/cols))
	}
}
