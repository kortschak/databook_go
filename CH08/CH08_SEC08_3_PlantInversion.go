//go:generate bash -c "rm -f CH08_SEC08_3_PlantInversion*.png"
//go:generate gd -o CH08_SEC08_3_PlantInversion.md CH08_SEC08_3_PlantInversion.go

package main

import (
	"fmt"
	"image/color"
	"log"
	"math"
	"math/cmplx"
	"slices"
	"strings"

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
	/*{md}
	Gonum does not provide transfer functions, so the `tf` type in the helper code below
	holds the coefficients of the polynomials.
	*/

	G := tf{num: poly{1, 1}, den: poly{1, -2}}         // (s+1)/(s-2)
	Gtrue := tf{num: poly{1, 0.9}, den: poly{1, -1.9}} // (s+0.9)/(s-1.9)

	K := tf{num: G.den, den: G.num} // 1/G

	L := K.mul(Gtrue)

	gm, pm, wg, wp := margin(L)
	fmt.Printf("Gain margin: %.4g at %.4g rad/s\n", gm, wg)
	fmt.Printf("Phase margin: %.4g degrees at %.4g rad/s\n", pm, wp)

	/*{md}
	The dashed vertical line is at the frequency where the magnitude is 0 dB. The Python
	code draws it at the wrong place, because it plots a frequency in radians per second
	on an axis in Hz. The phase never reaches 180 degrees, so there is no line for the
	gain margin.
	*/

	hz := floats.LogSpan(make([]float64, 500), 0.01, 10)
	mag, phase := bode(hz, system{col: color.RGBA{R: 31, G: 119, B: 180, A: 255}, response: L.at})
	for _, p := range []*plot.Plot{mag, phase} {
		ymin, ymax := math.Min(p.Y.Min, 0), p.Y.Max
		lines := []*plotter.Line{line([]float64{hz[0], hz[len(hz)-1]}, []float64{0, 0}, color.Black, 1.5)}
		for _, w := range []float64{wg, wp} {
			if !math.IsNaN(w) {
				f := w / (2 * math.Pi)
				lines = append(lines, line([]float64{f, f}, []float64{ymin, ymax}, color.Black, 1.5))
			}
		}
		for _, l := range lines {
			l.LineStyle.Dashes = []vg.Length{6, 3}
			p.Add(l)
		}
	}
	img := vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
	drawAligned(draw.New(img), mag, phase)
	show.PNG(img.Image(), "", "")

	CL := L.feedback()
	fmt.Println("Closed loop:", CL)

	/*{md}
	The poles of the closed loop are not found in the Python code. One of them has a
	positive real part, so the system is not stable. The controller cancels the unstable
	pole of the model, but the pole of the true system is in a slightly different place.
	Even exact cancellation would only hide the unstable mode, not stabilize it.
	*/

	fmt.Printf("Closed loop poles: %.4f\n", CL.den.roots())
}

/*{md}
The code below is helper code only.
*/

// tf is a transfer function.
type tf struct {
	num, den poly
}

// at returns the value of the transfer function at s.
func (g tf) at(s complex128) complex128 { return g.num.at(s) / g.den.at(s) }

// mul returns the transfer function of g and h in series.
func (g tf) mul(h tf) tf {
	return tf{num: g.num.mul(h.num), den: g.den.mul(h.den)}
}

// feedback returns the transfer function of g with negative unit feedback.
func (g tf) feedback() tf {
	return tf{num: g.num, den: g.den.addScaled(1, g.num)}
}

func (g tf) String() string { return fmt.Sprintf("(%v)/(%v)", g.num, g.den) }

// poly is a polynomial with the coefficient of the highest power first.
type poly []float64

func (p poly) at(s complex128) complex128 {
	var v complex128
	for _, c := range p {
		v = v*s + complex(c, 0)
	}
	return v
}

func (p poly) mul(q poly) poly {
	r := make(poly, len(p)+len(q)-1)
	for i, c := range p {
		floats.AddScaled(r[i:i+len(q)], c, q)
	}
	return r
}

// addScaled returns p + alpha*q.
func (p poly) addScaled(alpha float64, q poly) poly {
	r := make(poly, max(len(p), len(q)))
	copy(r[len(r)-len(p):], p)
	floats.AddScaled(r[len(r)-len(q):], alpha, q)
	return r
}

// reflect returns the polynomial with value p(-s) at s.
func (p poly) reflect() poly {
	r := slices.Clone(p)
	for i := len(r) - 2; i >= 0; i -= 2 {
		r[i] = -r[i]
	}
	return r
}

// roots returns the roots of p, which are the eigenvalues of its companion matrix.
func (p poly) roots() []complex128 {
	for len(p) != 0 && p[0] == 0 {
		p = p[1:]
	}
	n := len(p) - 1
	if n < 1 {
		return nil
	}
	companion := mat.NewDense(n, n, nil)
	for j, c := range p[1:] {
		companion.Set(0, j, -c/p[0])
	}
	for i := 1; i < n; i++ {
		companion.Set(i, i-1, 1)
	}
	var eig mat.Eigen
	ok := eig.Factorize(companion, mat.EigenNone)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	return eig.Values(nil)
}

func (p poly) String() string {
	var b strings.Builder
	for i, c := range p {
		switch {
		case i == 0 && c == 1 && len(p) > 1:
			// The coefficient is implied.
		case i == 0:
			fmt.Fprintf(&b, "%.4g", c)
		case c < 0:
			fmt.Fprintf(&b, " - %.4g", -c)
		default:
			fmt.Fprintf(&b, " + %.4g", c)
		}
		switch power := len(p) - 1 - i; power {
		case 0:
		case 1:
			b.WriteString("s")
		default:
			fmt.Fprintf(&b, "s^%d", power)
		}
	}
	return b.String()
}

// margin returns the gain and phase margins of the loop transfer function g, and
// the frequencies in radians per second where they are found. The frequency is NaN
// and the margin is infinite if there is no such frequency. If there is more than
// one, the margin smallest in size is returned. The gain margin is a ratio, compared
// by the size of its logarithm, and the phase margin is in degrees and may be
// negative. Crossings at zero frequency are ignored.
func margin(g tf) (gain, phase, wGain, wPhase float64) {
	gain, phase = math.Inf(1), math.Inf(1)
	wGain, wPhase = math.NaN(), math.NaN()

	// On the imaginary axis g(-s) is the conjugate of g(s), so g is real when
	// g(s) = g(-s) and has a magnitude of one when g(s)g(-s) = 1.
	num, den := g.num.reflect(), g.den.reflect()
	for _, w := range imaginaryRoots(g.num.mul(den).addScaled(-1, num.mul(g.den))) {
		h := real(g.at(complex(0, w)))
		if h < 0 && math.Abs(math.Log(-h)) < math.Abs(math.Log(gain)) {
			gain, wGain = -1/h, w
		}
	}
	for _, w := range imaginaryRoots(g.num.mul(num).addScaled(-1, g.den.mul(den))) {
		// The angle from the negative real axis.
		deg := cmplx.Phase(-g.at(complex(0, w))) * 180 / math.Pi
		if math.Abs(deg) < math.Abs(phase) {
			phase, wPhase = deg, w
		}
	}
	return gain, phase, wGain, wPhase
}

// imaginaryRoots returns the sizes of the roots of p that are on the positive
// imaginary axis.
func imaginaryRoots(p poly) []float64 {
	const tol = 1e-8
	var w []float64
	for _, r := range p.roots() {
		if imag(r) > 0 && math.Abs(real(r)) <= tol*cmplx.Abs(r) {
			w = append(w, imag(r))
		}
	}
	return w
}

// bode returns plots of the magnitude and phase of each of the systems at the
// frequencies in hz. The phase is between -180 and 180 degrees and is not
// unwrapped.
func bode(hz []float64, systems ...system) (mag, phase *plot.Plot) {
	mag, phase = plot.New(), plot.New()
	mag.Y.Label.Text = "Magnitude (dB)"
	phase.Y.Label.Text = "Phase (deg)"
	phase.X.Label.Text = "Frequency (Hz)"
	phase.Legend.Top = true
	for _, p := range []*plot.Plot{mag, phase} {
		p.X.Scale = plot.LogScale{}
		p.X.Tick.Marker = plot.LogTicks{Prec: -1}
		p.Add(plotter.NewGrid())
	}
	db := make([]float64, len(hz))
	deg := make([]float64, len(hz))
	for _, sys := range systems {
		for i, f := range hz {
			h := sys.response(complex(0, 2*math.Pi*f))
			db[i] = 20 * math.Log10(cmplx.Abs(h))
			deg[i] = cmplx.Phase(h) * 180 / math.Pi
		}
		mag.Add(line(hz, db, sys.col, 1))
		l := line(hz, deg, sys.col, 1)
		phase.Add(l)
		if sys.name != "" {
			phase.Legend.Add(sys.name, l)
		}
	}
	return mag, phase
}

// system is a transfer function with the name and color used to plot it.
type system struct {
	name     string
	col      color.Color
	response func(s complex128) complex128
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

// drawAligned draws the plots in p to dc in a column with their x-axes aligned.
func drawAligned(dc draw.Canvas, p ...*plot.Plot) {
	rows := make([][]*plot.Plot, len(p))
	for i, p := range p {
		rows[i] = []*plot.Plot{p}
	}
	tiles := draw.Tiles{Rows: len(p), Cols: 1, PadY: 5 * vg.Millimeter}
	for i, row := range plot.Align(rows, tiles, dc) {
		p[i].Draw(row[0])
	}
}
