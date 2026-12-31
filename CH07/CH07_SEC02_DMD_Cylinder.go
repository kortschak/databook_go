//go:generate bash -c "rm -f CH07_SEC02_DMD_Cylinder*.png"
//go:generate gd -o CH07_SEC02_DMD_Cylinder.md CH07_SEC02_DMD_Cylinder.go

package main

import (
	"bufio"
	"compress/zlib"
	"encoding/binary"
	"fmt"
	"image/color"
	"io"
	"log"
	"math"
	"math/cmplx"
	"os"
	"path/filepath"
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
	// VORTALL contains flow fields reshaped into column vectors
	x := readDoubles(filepath.FromSlash("../DATA/VORTALL.mat"), "VORTALL")
	points, snapshots := x.Dims()

	const r = 21
	phi, lambda, b := dmd(x.Slice(0, points, 0, snapshots-1), x.Slice(0, points, 1, snapshots), r)

	/*{md}
	The Python code does not show the eigenvalues or the amplitudes of the modes. The
	magnitudes of the eigenvalues are close to one, since the flow is periodic.
	*/

	fmt.Print(modeTable(lambda, b))

	// Plot Mode 2
	mode := make([]float64, points)
	for i := range mode {
		mode[i] = real(phi.At(i, 1))
	}
	v2 := mat.DenseCopyOf(mat.NewDense(nx, ny, mode).T())

	// normalize values... not symmetric
	vortmin, vortmax := -5.0, 5.0
	minval, maxval := mat.Min(v2), mat.Max(v2)
	if math.Abs(minval) < 5 && math.Abs(maxval) < 5 {
		vortmax = math.Min(math.Abs(minval), math.Abs(maxval))
		vortmin = -vortmax
	}
	v2.Apply(func(_, _ int, v float64) float64 {
		return math.Max(vortmin, math.Min(v, vortmax))
	}, v2)

	p := plot.New()
	p.Y.Tick.Marker = plot.TickerFunc(rowTicks)
	flow := plotter.NewHeatMap(grid{v2}, jet(256))
	flow.Min, flow.Max = vortmin, vortmax
	flow.Rasterized = true
	p.Add(flow)
	levels := []float64{-4, -2, -1, -0.5, -0.25, -0.155}
	floats.Scale(vortmax/5, levels)
	negative := plotter.NewContour(grid{v2}, slices.Clone(levels), nil)
	negative.LineStyles = []draw.LineStyle{{Color: color.Black, Width: 1, Dashes: []vg.Length{3.7, 1.6}}}
	floats.Scale(-1, levels)
	positive := plotter.NewContour(grid{v2}, levels, nil)
	positive.LineStyles = []draw.LineStyle{{Color: color.Black, Width: 0.4}}
	p.Add(negative, positive)

	/*{md}
	The Python code draws the cylinder as a marker with a size that depends on the size
	of the figure, and it is too large. Here, it is drawn with the radius that it has in
	the data, which is about 25 grid points.
	*/

	p.Add(circle(49, -99, 25)) // draw cylinder
	img := vgimg.New(24*vg.Centimeter, 11.5*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	h, err := plotter.NewHist(plotter.Values(mode), 128)
	if err != nil {
		log.Fatal(err)
	}
	h.FillColor = mplBlue
	h.LineStyle.Width = 0
	p = plot.New()
	p.Add(h)
	img = vgimg.New(15*vg.Centimeter, 10*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// Dimensions of the flow fields in VORTALL.mat.
const (
	nx = 449
	ny = 199
)

// readDoubles returns the named matrix of double precision values in the MAT-file
// at path.
func readDoubles(path, name string) *mat.Dense {
	const miDOUBLE = 9
	rows, cols, data := readMAT(path, name, miDOUBLE)
	x := mat.NewDense(rows, cols, nil)
	x.Apply(func(i, j int, _ float64) float64 {
		return math.Float64frombits(binary.LittleEndian.Uint64(data[8*(j*rows+i):]))
	}, x)
	return x
}

// readMAT returns the dimensions and column-major elements of the named matrix
// in the MATLAB 5 MAT-file at path. The elements are the little-endian bytes of
// the values, which must be stored as the given type.
func readMAT(path, name string, typ uint32) (rows, cols int, data []byte) {
	const (
		headerLen    = 128
		miMATRIX     = 14
		miCOMPRESSED = 15
	)

	f, err := os.Open(path)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	r := bufio.NewReader(f)
	_, err = r.Discard(headerLen)
	if err != nil {
		log.Fatal(err)
	}

	for {
		var tag struct{ Type, Len uint32 }
		err := binary.Read(r, binary.LittleEndian, &tag)
		if err == io.EOF {
			log.Fatalf("no variable %s in %s", name, path)
		}
		if err != nil {
			log.Fatal(err)
		}
		variable := io.LimitReader(r, int64(tag.Len))
		elem := variable
		if tag.Type == miCOMPRESSED {
			elem, err = zlib.NewReader(variable)
			if err != nil {
				log.Fatal(err)
			}
			err = binary.Read(elem, binary.LittleEndian, &tag)
			if err != nil {
				log.Fatal(err)
			}
		}
		if tag.Type != miMATRIX {
			log.Fatalf("unexpected element type %d in %s", tag.Type, path)
		}

		readElement(elem) // Array flags.
		_, dims := readElement(elem)
		_, gotName := readElement(elem)
		if string(gotName) == name {
			gotType, data := readElement(elem)
			if gotType != typ || len(dims) != 8 {
				log.Fatalf("%s is not a matrix with element type %d", name, typ)
			}
			rows := int(binary.LittleEndian.Uint32(dims[:4]))
			cols := int(binary.LittleEndian.Uint32(dims[4:]))
			return rows, cols, data
		}

		_, err = io.Copy(io.Discard, variable)
		if err != nil {
			log.Fatal(err)
		}
	}
}

// readElement returns the type and data of the next MAT-file data element.
func readElement(r io.Reader) (typ uint32, data []byte) {
	var tag [8]byte
	_, err := io.ReadFull(r, tag[:])
	if err != nil {
		log.Fatal(err)
	}
	typ = binary.LittleEndian.Uint32(tag[:4])
	if n := typ >> 16; n != 0 {
		// Elements of up to four bytes are held in the tag.
		return typ & 0xffff, tag[4 : 4+n]
	}
	n := int(binary.LittleEndian.Uint32(tag[4:]))
	data = make([]byte, (n+7)/8*8) // Elements are padded to eight bytes.
	_, err = io.ReadFull(r, data)
	if err != nil {
		log.Fatal(err)
	}
	return typ, data[:n]
}

// dmd returns the r modes of the rank r dynamic mode decomposition of the snapshots
// in the columns of x, where the columns of xprime are the snapshots that follow
// them. The modes are the columns of phi, and lambda and b are their eigenvalues
// and amplitudes. The modes are in no particular order.
func dmd(x, xprime mat.Matrix, r int) (phi *mat.CDense, lambda, b []complex128) {
	// Step 1
	var svd mat.SVD
	ok := svd.Factorize(x, mat.SVDThin)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	var u, v mat.Dense
	svd.UTo(&u)
	svd.VTo(&v)
	sigma := svd.Values(nil)[:r]
	rows, _ := u.Dims()
	cols, _ := v.Dims()
	ur := u.Slice(0, rows, 0, r)
	vr := v.Slice(0, cols, 0, r)

	// Step 2
	var xv, atilde mat.Dense // xv is xprime*vr*inv(sigma).
	xv.Mul(xprime, vr)
	xv.Apply(func(_, j int, v float64) float64 { return v / sigma[j] }, &xv)
	atilde.Mul(ur.T(), &xv)

	// Step 3
	var eig mat.Eigen
	ok = eig.Factorize(&atilde, mat.EigenRight)
	if !ok {
		log.Fatal("failed to find eigenvalues")
	}
	lambda = eig.Values(nil)
	var w mat.CDense
	eig.VectorsTo(&w)

	// Step 4
	phi = mulComplex(&xv, &w)
	wLambda := mat.NewCDense(r, r, nil)
	alpha1 := make([]float64, r)
	for i := range r {
		alpha1[i] = sigma[i] * vr.At(0, i)
		for j := range r {
			wLambda.Set(i, j, w.At(i, j)*lambda[j])
		}
	}
	return phi, lambda, solveComplex(wLambda, alpha1)
}

// mulComplex returns the product of a and b.
func mulComplex(a *mat.Dense, b *mat.CDense) *mat.CDense {
	bre, bim := parts(b)
	var re, im mat.Dense
	re.Mul(a, bre)
	im.Mul(a, bim)
	rows, cols := re.Dims()
	dst := mat.NewCDense(rows, cols, nil)
	for i := range rows {
		for j := range cols {
			dst.Set(i, j, complex(re.At(i, j), im.At(i, j)))
		}
	}
	return dst
}

// parts returns the real and imaginary parts of a.
func parts(a *mat.CDense) (re, im *mat.Dense) {
	rows, cols := a.Dims()
	re = mat.NewDense(rows, cols, nil)
	im = mat.NewDense(rows, cols, nil)
	for i := range rows {
		for j := range cols {
			re.Set(i, j, real(a.At(i, j)))
			im.Set(i, j, imag(a.At(i, j)))
		}
	}
	return re, im
}

// solveComplex returns the solution x to a*x = b. The mat package does not solve
// complex systems, so the real and imaginary parts of x are found by solving
//
//	[re(a) -im(a)] [re(x)]   [b]
//	[im(a)  re(a)] [im(x)] = [0]
func solveComplex(a *mat.CDense, b []float64) []complex128 {
	n := len(b)
	re, im := parts(a)
	blocks := mat.NewDense(2*n, 2*n, nil)
	blocks.Slice(0, n, 0, n).(*mat.Dense).Copy(re)
	blocks.Slice(n, 2*n, n, 2*n).(*mat.Dense).Copy(re)
	blocks.Slice(n, 2*n, 0, n).(*mat.Dense).Copy(im)
	im.Scale(-1, im)
	blocks.Slice(0, n, n, 2*n).(*mat.Dense).Copy(im)

	var sol mat.VecDense
	err := sol.SolveVec(blocks, mat.NewVecDense(2*n, append(slices.Clone(b), make([]float64, n)...)))
	if err != nil {
		log.Fatal(err)
	}
	x := make([]complex128, n)
	for i := range x {
		x[i] = complex(sol.AtVec(i), sol.AtVec(i+n))
	}
	return x
}

// modeTable returns a table of the eigenvalues and amplitudes of the modes.
func modeTable(lambda, b []complex128) string {
	var buf strings.Builder
	fmt.Fprintf(&buf, "mode        eigenvalue  |eigenvalue|  |amplitude|\n")
	for i, l := range lambda {
		fmt.Fprintf(&buf, "%4d %8.4f %+8.4fi %13.6f %12.4f\n", i+1, real(l), imag(l), cmplx.Abs(l), cmplx.Abs(b[i]))
	}
	return buf.String()
}

// grid is a matrix plotted with its first row at the top. Column numbers are on
// the x-axis and row numbers, negated, are on the y-axis. Negated numbers are used
// because plotter.Image is not drawn correctly with a plot.InvertedScale.
type grid struct {
	z *mat.Dense
}

func (g grid) Dims() (c, r int)   { r, c = g.z.Dims(); return c, r }
func (g grid) Z(c, r int) float64 { return g.z.At(-int(g.Y(r)), c) }
func (g grid) X(c int) float64    { return float64(c) }
func (g grid) Y(r int) float64    { rows, _ := g.z.Dims(); return float64(r - (rows - 1)) }

// rowTicks returns ticks for a y-axis of negated row numbers.
func rowTicks(min, max float64) []plot.Tick {
	ticks := plot.DefaultTicks{}.Ticks(-max, -min)
	for i := range ticks {
		ticks[i].Value = -ticks[i].Value
	}
	return ticks
}

// jet returns n colors of MATLAB's jet color map.
func jet(n int) colorTable {
	ramp := func(v float64) uint8 { return uint8(255 * math.Max(0, math.Min(v, 1))) }
	colors := make(colorTable, n)
	for i := range colors {
		v := 4 * float64(i) / float64(n-1)
		colors[i] = color.RGBA{
			R: ramp(1.5 - math.Abs(v-3)),
			G: ramp(1.5 - math.Abs(v-2)),
			B: ramp(1.5 - math.Abs(v-1)),
			A: 255,
		}
	}
	return colors
}

type colorTable []color.Color

func (t colorTable) Colors() []color.Color { return t }

// circle returns a filled circle with the given center and radius.
func circle(x, y, radius float64) *plotter.Polygon {
	xy := make(plotter.XYs, 100)
	for i := range xy {
		sin, cos := math.Sincos(2 * math.Pi * float64(i) / float64(len(xy)))
		xy[i] = plotter.XY{X: x + radius*cos, Y: y + radius*sin}
	}
	p, err := plotter.NewPolygon(xy)
	if err != nil {
		log.Fatal(err)
	}
	p.Color = color.Black
	return p
}

var mplBlue = color.RGBA{R: 31, G: 119, B: 180, A: 255}
