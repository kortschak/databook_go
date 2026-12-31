//go:generate bash -c "rm -f CH10_SEC03_ESCsinusoidal*.png"
//go:generate gd -o CH10_SEC03_ESCsinusoidal.md CH10_SEC03_ESCsinusoidal.go

package main

import (
	"image/color"
	"log"
	"math"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	J := func(u, t float64) float64 { return 25 - math.Pow(5-u-math.Sin(t), 2) }

	// Extremum Seeking Control Parameters
	const (
		freq  = 100.0 // sample frequency (in Hz)
		dt    = 1 / freq
		T     = 100.0            // total period of simulation (in seconds)
		A     = 0.2              // amplitude
		omega = 10 * 2 * math.Pi // 10 Hz (in radians per second)
		phase = 0
		K     = 5 // Integration gain
	)

	/*{md}
	Gonum does not provide digital filters, so the `highPass` type in the helper code
	below is a first order Butterworth filter. It is the same filter that the Python code
	gets from `scipy.signal.butter`, but does not allow for higher orders.
	*/

	const butterfreq = 2 // in Hz

	u := 0.0
	hpf := newHighPass(butterfreq, freq, J(u, 0))

	uhat := u
	n := int(math.Floor(T * freq))
	tspan := make([]float64, n)
	yvals := make([]float64, n)
	uhats := make([]float64, n)
	uvals := make([]float64, n)
	for i := range tspan {
		t := float64(i) * dt
		tspan[i] = t
		yvals[i] = J(u, t)

		xi := hpf.filter(yvals[i]) * math.Sin(omega*t+phase)
		uhat += xi * K * dt
		u = uhat + A*math.Sin(omega*t+phase)
		uhats[i] = uhat
		uvals[i] = u
	}

	// Figures
	input := plot.New()
	input.Add(plotter.NewGrid())
	for _, s := range []struct {
		name string
		y    []float64
		col  color.Color
	}{
		{name: "u", y: uvals, col: mplColors[0]},
		{name: "uhat", y: uhats, col: mplColors[1]},
	} {
		l := line(tspan, s.y, s.col, 1.2)
		input.Add(l)
		input.Legend.Add(s.name, l)
	}

	output := plot.New()
	output.X.Label.Text = "Time (s)"
	output.Y.Label.Text = "J"
	output.Add(plotter.NewGrid(), line(tspan, yvals, mplColors[0], 1.2))
	output.Y.Min, output.Y.Max = -1, 26

	img := vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
	drawAligned(draw.New(img), input, output)
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// highPass is a first order Butterworth high-pass filter.
type highPass struct {
	b0, b1, a1 float64 // y[n] = b0*x[n] + b1*x[n-1] - a1*y[n-1]
	x, y       float64 // previous input and output
}

// newHighPass returns a filter with the given cutoff frequency for samples taken at
// the frequency sample, in the same units. The input before the first sample is
// taken to be x0.
func newHighPass(cutoff, sample, x0 float64) *highPass {
	// This is the bilinear transform of s/(s+w), with w chosen so that the
	// cutoff is at the right frequency after the transform.
	w := math.Tan(math.Pi * cutoff / sample)
	return &highPass{
		b0: 1 / (1 + w),
		b1: -1 / (1 + w),
		a1: (w - 1) / (w + 1),
		x:  x0,
	}
}

// filter returns the filter output for the next sample, x.
func (f *highPass) filter(x float64) float64 {
	f.y = f.b0*x + f.b1*f.x - f.a1*f.y
	f.x = x
	return f.y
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

// mplColors holds the first of Matplotlib's default colors.
var mplColors = []color.Color{
	color.RGBA{R: 31, G: 119, B: 180, A: 255},
	color.RGBA{R: 255, G: 127, B: 14, A: 255},
}
