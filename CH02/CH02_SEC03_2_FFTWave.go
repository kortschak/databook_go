//go:generate bash -c "rm -f CH02_SEC03_2_FFTWave*.png"
//go:generate gd -o CH02_SEC03_2_FFTWave.md CH02_SEC03_2_FFTWave.go

package main

import (
	"fmt"
	"image/color"
	"log"
	"math"
	"math/cmplx"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/cmplxs"
	"gonum.org/v1/gonum/dsp/fourier"
	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/palette/brewer"
	"gonum.org/v1/plot/palette/moreland"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	c := 2.0  // Wave speed
	l := 20.0 // Length of domain
	n := 1000 // Number of discretization points
	dx := l / float64(n)
	x := floats.Span(make([]float64, n), -l/2, l/2-dx) // Define x domain

	// Define discrete wavenumbers
	fft := fourier.NewCmplxFFT(n)
	kappa := wavenumbers(fft, l)

	// Initial condition
	u0 := make([]complex128, n)
	for i, v := range x {
		u0[i] = complex(1/math.Cosh(v), 0)
	}
	u0Hat := fft.Coefficients(nil, u0)

	/*{md}
	Gonum does not provide an ODE solver, so the `odeint` function in the helper
	code below stands in for SciPy's. It works with complex values, so there
	is no need to split the state into real and imaginary parts.
	*/

	// Simulate in Fourier frequency domain
	dt := 0.025
	t := floats.Span(make([]float64, 100), 0, 99*dt)
	rhsWave := func(dst, uHat []complex128) {
		for i, k := range kappa {
			dst[i] = complex(0, -c) * k * uHat[i]
		}
	}
	uHat := odeint(rhsWave, u0Hat, t, 1e-8)

	// Inverse FFT to bring back to spatial domain
	u := make([][]float64, len(t))
	for i, v := range uHat {
		cmplxs.Scale(complex(1/float64(n), 0), v)
		u[i] = realOf(fft.Sequence(nil, v))
	}

	// Alternatively, simulate in spatial domain
	duHat := make([]complex128, n)
	rhsWaveSpatial := func(dst, u []complex128) {
		fft.Coefficients(duHat, u)
		for i, k := range kappa {
			duHat[i] *= 1i * k / complex(float64(n), 0)
		}
		fft.Sequence(dst, duHat)
		for i, du := range dst {
			dst[i] = complex(-c*real(du), 0)
		}
	}
	uSpatial := odeint(rhsWaveSpatial, u0, t, 1e-8)

	// Confirm that the two approaches agree
	var diff float64
	for i, v := range uSpatial {
		diff = math.Max(diff, floats.Distance(u[i], realOf(v), math.Inf(1)))
	}
	fmt.Printf("maximum difference between solutions: %.1g\n", diff)

	/*{md}
	Gonum does not provide 3D plots, so the waterfall is drawn in two dimensions
	with each line raised in proportion to its time.
	*/

	// Waterfall plot
	c1 := vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
	waterfall(x, t, u, 10).Draw(draw.New(c1))
	show.PNG(c1.Image(), "", "")

	// Image plot
	c2 := vgimg.New(15*vg.Centimeter, 12*vg.Centimeter)
	heatMap(x, t, u).Draw(draw.New(c2))
	show.PNG(c2.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// wavenumbers returns the discrete wavenumbers for the coefficients of fft over
// a domain of length l.
func wavenumbers(fft *fourier.CmplxFFT, l float64) []complex128 {
	n := fft.Len()
	kappa := make([]complex128, n)
	for i := range kappa {
		kappa[i] = complex(2*math.Pi*fft.Freq(i)*float64(n)/l, 0)
	}
	return kappa
}

// odeint returns the solution to dy/dt = rhs(y) at each of the times in t,
// starting from y0 at t[0]. The rhs function must write the derivative of y
// into dst and must not modify y. Steps are taken using the Dormand-Prince
// 5(4) method with the step size chosen to keep the estimated error of each
// element of y within tol, relative to the greater of one and its magnitude.
func odeint(rhs func(dst, y []complex128), y0 []complex128, t []float64, tol float64) [][]complex128 {
	k := make([][]complex128, len(dormandPrince))
	for i := range k {
		k[i] = make([]complex128, len(y0))
	}
	y := append([]complex128(nil), y0...)
	next := make([]complex128, len(y0))
	errs := make([]complex128, len(y0))

	sol := [][]complex128{append([]complex128(nil), y0...)}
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
					cmplxs.AddScaled(next, complex(step*a, 0), k[j])
				}
				rhs(k[s], next)
			}
			for j := range errs {
				errs[j] = 0
			}
			for s, e := range dormandPrinceErr {
				cmplxs.AddScaled(errs, complex(step*e, 0), k[s])
			}

			var worst float64
			for j, e := range errs {
				scale := tol * math.Max(1, cmplx.Abs(y[j]))
				worst = math.Max(worst, cmplx.Abs(e)/scale)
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
		sol = append(sol, append([]complex128(nil), y...))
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

func realOf(z []complex128) []float64 {
	return cmplxs.Real(make([]float64, len(z)), z)
}

// waterfall returns a plot of every nth row of u against x, with each line
// raised in proportion to its time. Ticks on the y-axis mark the zero of the
// line for that time.
func waterfall(x, t []float64, u [][]float64, n int) *plot.Plot {
	const spacing = 0.25

	p := plot.New()
	p.X.Label.Text = "x"
	p.Y.Label.Text = "t"
	colors := brewer.Paired[10].Colors()
	var ticks plot.ConstantTicks
	for i := 0; i < len(u); i += n {
		j := i / n
		base := spacing * float64(j)
		y := append([]float64(nil), u[i]...)
		floats.AddConst(base, y)
		p.Add(line(x, y, colors[j%len(colors)]))
		ticks = append(ticks, plot.Tick{Value: base, Label: fmt.Sprintf("%.3g", t[i])})
	}
	p.Y.Min = math.Min(p.Y.Min, 0) // Include the tick for the first line.
	p.Y.Tick.Marker = ticks
	return p
}

func line(x, y []float64, col color.Color) *plotter.Line {
	l, err := plotter.NewLine(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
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

// heatMap returns a plot of u with x on the x-axis and t on the y-axis.
func heatMap(x, t []float64, u [][]float64) *plot.Plot {
	p := plot.New()
	p.X.Label.Text = "x"
	p.Y.Label.Text = "t"
	colors := moreland.Kindlmann()
	colors.SetMax(1)
	h := plotter.NewHeatMap(grid{x: x, y: t, z: u}, colors.Palette(256))
	h.Rasterized = true
	p.Add(h)
	return p
}

type grid struct {
	x, y []float64
	z    [][]float64
}

func (g grid) Dims() (c, r int)   { return len(g.x), len(g.y) }
func (g grid) Z(c, r int) float64 { return g.z[r][c] }
func (g grid) X(c int) float64    { return g.x[c] }
func (g grid) Y(r int) float64    { return g.y[r] }
