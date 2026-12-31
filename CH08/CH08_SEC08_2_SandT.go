//go:generate bash -c "rm -f CH08_SEC08_2_SandT*.png"
//go:generate gd -o CH08_SEC08_2_SandT.md CH08_SEC08_2_SandT.go

package main

import (
	"fmt"
	"image/color"
	"log"
	"math"
	"math/cmplx"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	/*{md}
	Gonum does not provide transfer functions. They are functions of a complex number,
	so Go functions can be used to find the frequency response.
	*/

	L := func(s complex128) complex128 { return 1 / s }             // loop transfer function
	S := func(s complex128) complex128 { return 1 / (1 + L(s)) }    // sensitivity
	T := func(s complex128) complex128 { return L(s) / (1 + L(s)) } // complementary sensitivity

	mag, phase := bode(floats.LogSpan(make([]float64, 500), 0.01, 10),
		system{name: "L", col: mplColors[0], response: L},
		system{name: "S", col: mplColors[1], response: S},
		system{name: "T", col: mplColors[2], response: T},
	)
	phase.Y.Tick.Marker = degreeTicks{}
	phase.Y.Min, phase.Y.Max = -90, 90
	img := vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
	drawAligned(draw.New(img), mag, phase)
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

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

// degreeTicks places ticks at multiples of 45 degrees.
type degreeTicks struct{}

func (degreeTicks) Ticks(min, max float64) []plot.Tick {
	const step = 45
	var ticks []plot.Tick
	for v := step * math.Ceil(min/step); v <= max; v += step {
		ticks = append(ticks, plot.Tick{Value: v, Label: fmt.Sprint(v)})
	}
	return ticks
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
	color.RGBA{R: 44, G: 160, B: 44, A: 255},
	color.RGBA{R: 214, G: 39, B: 40, A: 255},
}
